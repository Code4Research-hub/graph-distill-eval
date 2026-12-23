"""Base class every distillation method plugs into.

A method folder (methods/<name>/) contains the ORIGINAL, UNMODIFIED authors' code plus
one thin adapter, ``adapter.py``, exposing ``class Distiller(BaseDistiller)``. The adapter
only (a) translates our PyG ``Data`` into whatever the original code expects,
(b) calls the original entry point, (c) converts the raw output into PyG in ``to_pyg``.

Budget: ONE project-wide control, ``n_syn = int(ratio * N)`` (N = all nodes of the real graph). Each adapter
translates it into whatever its method takes (a rate, nodes per class, a node count, ...) WITHOUT changing the
method's pipeline; the method's own definition lives in its ratios.py and is recorded in the metadata
(``native_ratio``, ``ratio_definition``). The achieved size is recorded next to the requested one, and every output
gets the size accounting of common/size.py (nodes, undirected edges, feature/edge bytes, labels separately, ratios to
the real graph). Structure-free methods are out of scope; labels may be soft (``y_soft``) and are kept as is.
"""
from __future__ import annotations

import abc
import time
from typing import Any, ClassVar, Dict, List, Optional, Sequence

import torch


class MethodConfigError(Exception):
    """Method has no usable configuration for this (dataset, ratio), e.g. no tuned
    hyperparameters in the original repo. Reported as status 'NO_CONFIG', never guessed."""


class DistillationOOM(Exception):
    """Raised when a method runs out of (GPU or host) memory. Reported as 'OOM', not fixed."""


class BaseDistiller(abc.ABC):
    #: unique folder/registry name, e.g. "gcond"
    name: ClassVar[str] = ""
    #: free-text, copied into output metadata (what does `ratio` mean for THIS method?)
    ratio_definition: ClassVar[str] = "TODO: describe how this method defines its ratio"
    #: method-native ratios per dataset, e.g. {"cora": [0.013, 0.026, 0.052]}
    #: (usually imported from this method's ratios.py)
    ratios: ClassVar[Dict[str, Sequence[float]]] = {}
    #: free-text note on the task setting: "transductive" | "inductive"
    setting: ClassVar[str] = "transductive"
    #: True if the ORIGINAL distillation loop trains/uses a GNN. Such methods must use the
    #: shared GNN (common/gnn.py) or report the deviation in `gnn_policy`.
    uses_gnn: ClassVar[bool] = False
    gnn_policy: ClassVar[str] = "n/a"      # "shared" | "original" | "n/a"

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 **method_kwargs: Any):
        self.device = device
        self.method_kwargs = method_kwargs

    # ---- to implement per method -------------------------------------------------
    @abc.abstractmethod
    def distill_raw(self, data, ratio: float, seed: int) -> Any:
        """Call the ORIGINAL method code. `data` is the common PyG Data from dataset_loader.
        Return whatever the original code produces (tensors, tuple, dict, ...)."""

    @abc.abstractmethod
    def to_pyg(self, raw: Any, data) -> "torch_geometric.data.Data":  # noqa: F821
        """Convert the raw output into a PyG Data: x, edge_index (may be empty for
        structure-free methods), y, and anything else the method produces."""

    # ---- optional hooks ----------------------------------------------------------
    def supported_ratios(self, dataset: str) -> List[float]:
        return list(self.ratios.get(dataset, []))

    def check_ratio(self, dataset: str, ratio: float) -> None:
        """Default: warn-free pass. Override to enforce the method's valid range."""
        if not (ratio > 0):
            raise ValueError(f"ratio must be > 0, got {ratio}")

    # ---- fixed pipeline ----------------------------------------------------------
    def run(self, data, ratio: float, seed: int = 0):
        """Distill -> PyG Data (+ standard metadata). Returns (distilled, info).
        info['status'] is 'ok' or 'OOM'; any other exception propagates."""
        self.check_ratio(data.name, ratio)
        if int(ratio * data.num_nodes) < data.num_classes:      # budget cannot hold one node per class
            return None, {"method": self.name, "dataset": data.name, "ratio": ratio, "seed": seed,
                          "status": "TOO_FEW_NODES", "n_syn_requested": int(ratio * data.num_nodes),
                          "num_classes": int(data.num_classes), "seconds": 0.0,
                          "error": f"int({ratio} * {data.num_nodes}) = {int(ratio * data.num_nodes)} synthetic "
                                   f"nodes < {data.num_classes} classes; not run, size NOT raised"}
        _seed_everything(seed)
        use_cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        info: Dict[str, Any] = {"method": self.name, "dataset": data.name, "ratio": ratio,
                                "ratio_definition": self.ratio_definition,
                                "setting": self.setting, "seed": seed,
                                "uses_gnn": self.uses_gnn, "gnn_policy": self.gnn_policy,
                                "split": data.split_name,
                                "node_mode": data.node_mode, **{k: data.meta[k] for k in (
                                    "num_distill", "num_heldout", "heldout_frac", "heldout_seed",
                                    "heldout_hash", "distill_hash")}}
        try:
            raw = self.distill_raw(data, ratio, seed)
            out = self.to_pyg(raw, data)
        except MethodConfigError as e:
            return None, {**info, "status": "NO_CONFIG", "error": str(e),
                          "seconds": time.time() - t0}
        except (MemoryError, torch.cuda.OutOfMemoryError) as e:
            return None, self._oom_info(info, e, t0)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                return None, self._oom_info(info, e, t0)
            raise
        info["seconds"] = time.time() - t0
        info["n_syn_requested"] = int(ratio * data.num_nodes)
        info["peak_gpu_mb"] = (torch.cuda.max_memory_allocated() / 2 ** 20) if use_cuda else 0.0
        out = self.finalize(out, data, info)
        info["status"] = "ok"
        return out, info

    def _oom_info(self, info, exc, t0):
        """OOM is reported as OOM (never worked around) but with proof: exception type, message
        (CUDA's message states the size of the failed allocation and the GPU capacity) and the
        traceback tail, printed and stored in the json so a mislabeled error is visible."""
        import gc
        import traceback
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        gpu = {}
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gpu = {"gpu": p.name, "gpu_total_gb": round(p.total_memory / 2 ** 30, 1),
                   "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        print(f"[OOM] {info['method']} {info['dataset']} r={info['ratio']}: "
              f"{type(exc).__name__}: {str(exc)[:300]}\n{tb[-1500:]}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()          # so the next ratio in the same process can start clean
        return {**info, "status": "OOM", "seconds": time.time() - t0,
                "oom_type": type(exc).__name__, "oom_message": str(exc)[:500],
                "oom_traceback_tail": tb[-1500:], **gpu}

    def finalize(self, out, data, info):
        """Validate labels, attach node sets and the standard metadata/size block to the distilled PyG graph."""
        from common.size import graph_size, size_ratios
        n = out.x.size(0)
        if getattr(out, "y_soft", None) is not None:              # soft labels survive as they are
            ys = out.y_soft.float()
            if ys.dim() != 2 or ys.size(0) != n or ys.size(1) != data.num_classes:
                raise ValueError(f"y_soft must be [n_syn, C]=[{n}, {data.num_classes}], got {tuple(ys.shape)}")
            out.y_soft = ys
            if getattr(out, "y", None) is None:
                out.y = ys.argmax(1)                              # hard view, convenience only
        out.node_mode = data.node_mode
        out.heldout_idx = data.heldout_mask.nonzero(as_tuple=True)[0]   # same set for every method
        out.distill_idx = data.distill_mask.nonzero(as_tuple=True)[0]
        size = graph_size(out.x, out.edge_index, getattr(out, "edge_weight", None), out.y,
                          getattr(out, "y_soft", None))
        ratios = size_ratios(size, data.meta["size"])
        info.update(n_syn_achieved=n, ratio_achieved=n / data.num_nodes, size=size, real_size=data.meta["size"],
                    **ratios)
        info["n_syn_gap"] = n - info["n_syn_requested"]
        info.update(num_nodes=int(n), num_edges=int(size["num_edges"]),
                    lp_edges_removed=bool(data.meta.get("lp_edges_removed", False)),
                    edge_split_hash=data.meta.get("edge_split_hash"))       # printed by distill.py
        out.meta = {**info, "num_nodes": int(n), "num_edges": size["num_edges"],
                    "orig_num_nodes": int(data.num_nodes), "orig_num_edges": int(data.meta["num_edges"])}
        return out


def _seed_everything(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
