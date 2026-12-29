"""DisCo (Xiao, Wang, Liu; WWW 2025, "Disentangled Condensation for Large-scale Graphs") adapter.

Original code lives UNTOUCHED in ./original (BangHonor/DisCo @ 926429c). DisCo is GNN-free and two-stage: (1) NODE condensation: a teacher MLP is
pre-trained on the labelled nodes' features; the synthetic features X' (initialised from random real nodes of each class) are optimised with
cross-entropy of the frozen teacher + alpha * class-centroid alignment (MSE of class means) + beta * anchor loss (distance to the mean of the `anchor`
nearest real nodes of the class, faiss k-NN); (2) EDGE translation: an MLP edge predictor is pre-trained on the REAL graph (pairs of
[h_v ; max-aggregated neighbour features], 3 negatives per positive), applied to every pair of synthetic nodes (their neighbour features are those of
their nearest real anchors), symmetrised and thresholded at delta. Nothing is bi-level.

The released script is one file that runs argparse/CUDA/data loading at import and the evaluation GNN training in `__main__`. The adapter executes
the part before `if __name__ == '__main__':` (argparse, imports, function definitions; the authors' argparse DEFAULTS are therefore used for every
option we do not set), re-states the `__main__` setup lines in order and calls the ORIGINAL generate_labels_syn, get_ini_feat, link_prediction,
node_condensation and edge_construction of the transductive script. train_on_syn_graph (evaluation) is not run. What the adapter does itself (glue):
  * data: the common PyG graph; the "labelled training nodes" are data.distill_mask (every other label replaced by 0 before DisCo sees it, tested).
    The authors' fixed splits (Cora 140 labels) are not used; with node_mode heldout 80 % of the nodes are labelled, so DisCo's per-class rate is
    the rate that gives about n_syn nodes. The transductive script is used for ALL datasets (the authors ran Reddit inductively; here every method
    is transductive). The authors' idx_test is replaced by the first distillation nodes (only used for a console print).
  * features: the authors' get_dataset space (row-normalised; plus StandardScaler on the labelled rows for ogbn-arxiv), stored as feat_norm.
  * budget: see ratios.py. The ceil-per-class allocation is the original; only the rate is chosen.
  * edge predictor / teacher MLP / features are cached on disk by the original under names with only dataset, seed (and rate). The adapter gives
    every run its own cache root keyed by dataset, seed, node mode, distillation-set hash, hash of the REAL edges given (so --lp-remove-edges can
    never reuse a predictor trained on other edges), and all hyper-parameters except rate / threshold; the predictor and teacher are reused across
    ratios (they do not depend on it). RNGs are re-seeded before each stage so a result does not depend on what was cached.
  * torch_sparse's SparseTensor + MessagePassing('max') (link_prediction) are replaced by glue.SparseAdj / glue.MaxAggregator (same max
    aggregation, chunked); `.cuda()` is a no-op on CPU runs only (glue.cpu_cuda_shim).
  * output: probabilities >= threshold (symmetrised mean); the authors' diagonal (weight 1) is dropped in to_pyg (GCNConv re-adds a weight-1 loop
    for a node without one, so the authors' GCN is unaffected; GIN would count it twice).
Reported, NOT fixed (DOCUMENTATION.md): the transductive script default threshold 1.00 keeps only saturated probabilities (we default to 0.99); the edge-predictor epochs are hard-coded per
dataset; edge_construction allocates a dense n x n matrix on the host (n = n_syn).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse as sp
from torch_geometric.data import Data

from common.features import apply_feature_norm, fit_feature_norm
from common.ram import PredictedMemoryError, gib, total_ram_bytes
from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from .glue import MaxAggregator, SparseAdj, cpu_cuda_shim, int64_stays_on_cpu
from .ratios import (AUTHOR_DATASETS, AUTHOR_LOOP, AUTHOR_THRESHOLD, BORROWED_LOOP, DEFAULT_THRESHOLD, SCRIPT_DEFAULT_THRESHOLD, RATIO_DEFINITION, RATIOS,
                     edge_predictor_epochs, feature_mode)

HERE = Path(__file__).parent
ORIG = HERE / "original"
SCRIPT = ORIG / "LargeScaleCondensing.py"
STUBS = ["deeprobust", "deeprobust.graph", "deeprobust.graph.data", "ogb", "ogb.nodeproppred", "torch_scatter", "torch_sparse", "torchvision"]
ATTR_STUBS = {"torch_geometric.utils": ["dropout_adj"]}
NAMES = ["utils", "models.basicgnn_large", "models.mlp", "models.parametrized_adj_lp"]
SCRIPT_STOP = "if __name__ == '__main__':"
PEAK_FACTOR_DENSE = 3.0   # edge_construction: adj_syn, then adj_syn + adj_syn.T and the division each allocate another n x n (read from the code, not measured)
CACHE_VERSION = "v1"


def _need_faiss():
    try:
        import faiss  # noqa: F401
    except ImportError as e:
        raise MethodConfigError("DisCo needs faiss (k-NN anchors). Install it: pip install faiss-cpu") from e


def _hash_edges(edge_index: torch.Tensor) -> str:
    h = hashlib.md5()
    ei = edge_index.contiguous()
    step = 1 << 24
    for s in range(0, ei.size(1), step):
        h.update(ei[:, s:s + step].numpy().tobytes())
    return h.hexdigest()[:12]


def class_budget(counts: dict, rate: float) -> dict:
    """The original generate_labels_syn arithmetic: ceil(count * rate) per class."""
    return {c: math.ceil(num * rate) for c, num in counts.items()}


def choose_rate(counts: dict, n_syn: int):
    """Smallest rate whose total >= n_syn (bisection; the total is a monotone step function of the rate) vs the largest rate below it: take the
    closer total (ties: the one not above n_syn). Returns (rate, total)."""
    lo, hi = 0.0, 1.0
    if sum(class_budget(counts, hi).values()) < n_syn:
        return hi, sum(class_budget(counts, hi).values())
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(class_budget(counts, mid).values()) >= n_syn:
            hi = mid
        else:
            lo = mid
    t_hi = sum(class_budget(counts, hi).values())
    t_lo = sum(class_budget(counts, lo).values()) if lo > 0 else 0
    if lo > 0 and t_lo >= len(counts) and (n_syn - t_lo) <= (t_hi - n_syn):
        return lo, t_lo
    return hi, t_hi


class Distiller(BaseDistiller):
    name = "disco"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"       # no GNN: a teacher MLP (frozen) and an edge-predictor MLP; the authors' evaluation GNNs are not used

    # method_kwargs: threshold=None (project default 0.99, see ratios.py), size_mode="match"|"rate", reduction_rate=None (override),
    # hparams={argparse name: value} (any option of the original script), cache_dir=None, edge_pred="aggr"
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def _load_script(self, argv):
        """Execute the original script up to `__main__`: argparse (with argv), imports, function definitions. Returns its namespace."""
        code = SCRIPT.read_text()
        assert code.count(SCRIPT_STOP) == 1
        ns = {"__name__": "disco_original", "__file__": str(SCRIPT)}
        old_argv, old_env = sys.argv, os.environ.get("CUDA_LAUNCH_BLOCKING")
        sys.argv = [str(SCRIPT), *map(str, argv)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):       # the script prints its args
                exec(compile(code.split(SCRIPT_STOP)[0], str(SCRIPT), "exec"), ns)
        finally:
            sys.argv = old_argv
            if old_env is None:
                os.environ.pop("CUDA_LAUNCH_BLOCKING", None)      # the script forces synchronous CUDA; do not leak that into later steps
            else:
                os.environ["CUDA_LAUNCH_BLOCKING"] = old_env
        return ns

    def distill_raw(self, data, ratio, seed):
        _need_faiss()
        mk = self.method_kwargs
        if mk.get("edge_pred", "aggr") != "aggr":
            raise MethodConfigError("only the authors' main variant edge_pred='aggr' is supported")
        ds = data.name
        dev = str(self.device)
        use_cuda = dev.startswith("cuda") and torch.cuda.is_available()
        n, d = data.num_nodes, data.x.size(1)
        n_syn = int(ratio * n)
        train_mask = data.distill_mask
        idx_train = train_mask.nonzero(as_tuple=True)[0].numpy()               # ascending
        labels_np = data.y.clone().numpy()
        labels_np[~train_mask.numpy()] = 0                                     # held-out labels never reach DisCo
        nclass = int(data.num_classes)
        counts = {int(c): int(v) for c, v in zip(*np.unique(labels_np[idx_train], return_counts=True))}
        if len(counts) < nclass or int(labels_np.max()) + 1 != nclass:
            raise MethodConfigError(f"class(es) {sorted(set(range(nclass)) - set(counts))} have no distillation node")
        ntrain = len(idx_train)

        # ---- budget -> DisCo's reduction rate
        size_mode = mk.get("size_mode", "match")
        if mk.get("reduction_rate") is not None:
            rate, total = float(mk["reduction_rate"]), sum(class_budget(counts, float(mk["reduction_rate"])).values())
            size_mode = "given"
        elif size_mode == "rate":
            rate = n_syn / ntrain
            total = sum(class_budget(counts, rate).values())
        else:
            rate, total = choose_rate(counts, n_syn)
        threshold = mk.get("threshold")
        thr_src = "method_kwargs"
        if threshold is None:
            threshold = DEFAULT_THRESHOLD
            thr_src = ("project default 0.99 (paper's recommended set; authors' inductive/Reddit default); DEPARTS from the transductive script's "
                       f"default {SCRIPT_DEFAULT_THRESHOLD}")
        departs = float(threshold) != SCRIPT_DEFAULT_THRESHOLD
        loop = AUTHOR_LOOP.get(ds, BORROWED_LOOP)
        hp = dict(mk.get("hparams", {}))
        hp.setdefault("condensing_loop", loop)

        # ---- the guard for the dense n_syn x n_syn matrix of edge_construction (host RAM)
        est = total * total * 4
        ram = total_ram_bytes()
        guard = {"n_syn_actual": int(total), "dense_matrix_bytes": int(est), "ram_bytes": ram, "peak_factor_from_code": PEAK_FACTOR_DENSE,
                 "peak_bytes_estimate": int(est * PEAK_FACTOR_DENSE), "outcome": "fits"}
        if ram is not None and est > ram:
            guard["outcome"] = "predicted_oom"
            raise PredictedMemoryError(f"PREDICTED by our guard, nothing was run: edge_construction allocates a dense {total}x{total} float32 matrix "
                                       f"({gib(est)}) > the {gib(ram)} of RAM available here (the original would fail at torch.zeros(n, n))")

        # ---- data in the authors' space
        fmode = feature_mode(ds)
        finfo = fit_feature_norm(data.x.float(), fmode, train_mask)
        feat_cpu = apply_feature_norm(data.x.float(), finfo).float().contiguous()
        edge_index = data.edge_index
        ehash = _hash_edges(edge_index)
        cache_key = {"v": CACHE_VERSION, "dataset": ds, "seed": seed, "node_mode": data.node_mode, "distill_hash": data.meta.get("distill_hash"),
                     "edges": ehash, "hparams": {k: hp[k] for k in sorted(hp) if k != "reduction_rate"}, "feature_mode": fmode}
        khash = hashlib.md5(json.dumps(cache_key, sort_keys=True, default=str).encode()).hexdigest()[:12]
        cache_dir = Path(mk.get("cache_dir") or os.environ.get("GDE_DISCO_CACHE") or HERE.parents[1] / "disco_cache")
        root = cache_dir / f"{ds}_s{seed}_{khash}"
        for sub in ("temp", "saved_ours_large", "saved_model_large/teacher", "saved_model_large/student"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        (root / "key.json").write_text(json.dumps(cache_key, indent=1, default=str))
        pge_file = root / "saved_ours_large" / f"pge_aggr_max_{ds}_{seed}.pt"
        teacher_file = root / "saved_model_large" / "teacher" / f"MLP_4_{ds}_{seed}.pt"
        done_marker = root / "saved_ours_large" / "pge_complete.json"
        # The original saves the predictor DURING training (every 100 epochs when accuracy improves), so a killed run leaves a half-trained file. It counts as
        # finished only if our marker exists, or a LATER stage (the teacher, trained after the predictor) already exists (caches of earlier versions).
        restarted = False
        if pge_file.exists() and not (done_marker.exists() or teacher_file.exists()):
            pge_file.unlink()
            restarted = True
        had = {"edge_predictor": pge_file.exists(), "teacher": teacher_file.exists(), "edge_predictor_restarted_incomplete": restarted}

        argv = ["--dataset", ds, "--seed", seed, "--reduction_rate", repr(rate), "--threshold", repr(float(threshold)),
                "--gpu_id", int(dev.split(":")[1]) if (use_cuda and ":" in dev) else 0]
        for k, v in hp.items():
            argv += [f"--{k}", v]
        t0 = time.time()
        timing = {}
        with isolated_import(ORIG, NAMES, stubs=STUBS, attr_stubs=ATTR_STUBS) as mods:
            utils_mod = mods.utils
            with cpu_cuda_shim(not use_cuda):
                ns = self._load_script(argv)
                args = ns["args"]
                ns["SparseTensor"], ns["MessagePassing"] = SparseAdj, MaxAggregator       # torch_sparse / PyG max aggregation stand-ins (glue.py)
                device = "cuda" if use_cuda else "cpu"
                ns["device"] = device
                ns["root"] = str(root)

                # ---- the `__main__` setup lines of the original, in order
                A = sp.csr_matrix((np.ones(edge_index.shape[1]), (edge_index[0].numpy(), edge_index[1].numpy())), shape=(n, n))
                feat = torch.FloatTensor(feat_cpu.numpy()).detach().cuda()
                adj = utils_mod.to_tensor(A, device="cpu").detach()
                labels = torch.LongTensor(labels_np).cuda()
                idx_test = idx_train[: min(512, ntrain)]                                  # only for the original's console print of an MLP accuracy
                ns.update(feat=feat, adj=adj, labels=labels, idx_train=idx_train, idx_test=idx_test,
                          feat_train=feat[idx_train], feat_test=feat[idx_test], labels_train=labels[idx_train], labels_test=labels[idx_test],
                          d=d, nclass=nclass)
                pge_edge = ns["PGE_Edge"](nfeat=(1 + args.aggr_layer) * d, device=device, args=args).cuda()
                ns["pge_edge"] = pge_edge

                def stage(k):
                    import random
                    random.seed(seed + 1000 * k); np.random.seed(seed + 1000 * k)
                    torch.manual_seed(seed + 1000 * k)
                    if use_cuda:
                        torch.cuda.manual_seed_all(seed + 1000 * k)

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ts = time.time()
                    if not pge_file.exists():
                        stage(1)
                        ns["link_prediction"](pge_edge, 10000)
                        done_marker.write_text(json.dumps({"epochs": edge_predictor_epochs(ds)}))
                    pge_edge.load_state_dict(torch.load(pge_file))
                    timing["edge_predictor_s"] = time.time() - ts

                    labels_syn, num_class_dict = ns["generate_labels_syn"]()
                    labels_syn = torch.LongTensor(labels_syn).cuda()
                    nsyn = len(labels_syn)
                    feat_syn = torch.nn.Parameter(torch.FloatTensor(nsyn, d).cuda())
                    ns.update(labels_syn=labels_syn, n=nsyn, feat_syn=feat_syn, num_class_dict=num_class_dict)
                    index, index_syn, coeff, coeff_sum = [], [], [], 0
                    for c in range(nclass):
                        index.append(torch.where(ns["labels_train"] == c))
                        index_syn.append(torch.where(labels_syn == c))
                        if c in num_class_dict:
                            coe = num_class_dict[c] / max(num_class_dict.values())
                            coeff_sum += coe
                            coeff.append(coe)
                        else:
                            coeff.append(0)
                    coeff_sum = torch.tensor(coeff_sum).to(device)
                    import faiss
                    knn_class = []
                    for c in range(nclass):
                        if c in num_class_dict:
                            knn = faiss.IndexFlatL2(d)
                            knn.add(ns["feat_train"][index[c]].cpu().numpy())
                            knn_class.append(knn)
                        else:
                            knn_class.append(0)
                    ns.update(index=index, index_syn=index_syn, coeff=coeff, coeff_sum=coeff_sum, knn_class=knn_class)

                    stage(2)
                    if args.init == "kcenter":
                        feat_syn.data.copy_(ns["get_kcenter_feat"](ns["feat_train"]))
                    else:
                        feat_syn.data.copy_(ns["get_ini_feat"](ns["feat_train"]))
                    ts = time.time()
                    feat_file = root / "saved_ours_large" / f"feat_{ds}_{args.anchor}_{args.reduction_rate}_{seed}.pt"
                    had["features"] = feat_file.exists()
                    if not feat_file.exists():
                        stage(3)
                        ns["node_condensation"]()
                    feat_syn = torch.load(feat_file, map_location="cpu").detach().cuda()
                    ns["feat_syn"] = feat_syn
                    timing["node_condensation_s"] = time.time() - ts
                    ts = time.time()
                    with (int64_stays_on_cpu() if use_cuda else contextlib.nullcontext()):
                        edge_index_syn, edge_weight_syn = ns["edge_construction"]()
                    timing["edge_construction_s"] = time.time() - ts
                log = buf.getvalue()
        raw = {"x_syn": feat_syn.detach().cpu(), "y_syn": labels_syn.cpu(), "edge_index": edge_index_syn.cpu(), "edge_weight": edge_weight_syn.cpu(),
               "feat_norm": finfo, "n_syn": n_syn, "rate": rate, "size_mode": size_mode, "class_budget": {int(k): int(v) for k, v in num_class_dict.items()},
               "threshold": float(threshold), "threshold_source": thr_src, "threshold_departs_from_transductive_script": departs, "script_default_threshold": SCRIPT_DEFAULT_THRESHOLD, "hparams": {k: getattr(args, k) for k in vars(args)},
               "edge_predictor_epochs": edge_predictor_epochs(ds), "cache_root": str(root), "cache_hit": had, "timing": timing,
               "memory_guard": guard, "n_labelled": ntrain, "author_dataset": ds in AUTHOR_DATASETS, "feature_mode": fmode,
               "seconds_total": time.time() - t0, "log_tail": log[-1500:]}
        return raw

    def to_pyg(self, raw, data):
        ei, ew = raw["edge_index"], raw["edge_weight"]
        keep = ei[0] != ei[1]
        loops = int((~keep).sum())
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei[:, keep], edge_weight=ew[keep], num_nodes=raw["x_syn"].size(0))
        out.edge_weight_is_normalized = False
        out.edge_directed = False
        out.feat_norm = raw["feat_norm"]
        e = int(keep.sum()) // 2
        out.native_ratio = raw["rate"]
        n_syn = out.num_nodes
        out.disco_info = {
            "reduction_rate_used": raw["rate"], "size_mode": raw["size_mode"], "class_budget": raw["class_budget"], "n_labelled": raw["n_labelled"],
            "threshold": raw["threshold"], "threshold_source": raw["threshold_source"],
            "threshold_departs_from_transductive_script": raw["threshold_departs_from_transductive_script"], "script_default_threshold": raw["script_default_threshold"], "self_loops_dropped": loops,
            "undirected_edges": e, "isolated_nodes": int(n_syn - torch.unique(out.edge_index).numel()),
            "edge_weight_min": float(ew[keep].min()) if keep.any() else None,
            "edge_predictor_epochs": raw["edge_predictor_epochs"], "hparams": raw["hparams"], "feature_mode": raw["feature_mode"],
            "hparams_tuned": None, "hparams_source": "authors' argparse defaults + condensing_loop per dataset (borrowed 1500 for datasets they did not run)"
            if not raw["author_dataset"] else "authors' script settings", "author_dataset": raw["author_dataset"],
            "cache_root": raw["cache_root"], "cache_hit": raw["cache_hit"], "timing": raw["timing"], "memory_guard": raw["memory_guard"],
            "seconds_total": raw["seconds_total"], "variant": "DisCo main (edge_pred=aggr), transductive script, no evaluation GNN"}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.disco_info, native_ratio=out.native_ratio)
        info.update(out.disco_info, native_ratio=out.native_ratio)
        return out
