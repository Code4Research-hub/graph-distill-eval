"""GDEM (Liu, Bo, Shi; ICML 2024, "Graph Distillation with Eigenbasis Matching") adapter.

Original code lives UNTOUCHED in ./original (flat: agent.py dataset.py utils.py feat_init.py
model/ config/). Pipeline reproduced here = preprocess.py -> feat_init.py -> distill.py glue,
re-driven from our loader's PyG Data. Deviations from running the scripts (all glue, none in
original files):
  * input comes from dataset_loader (via original Transd2Ind) instead of get_dataset/DataGraphSAINT
  * the GNN/MLP accuracy evaluation that original GraphAgent.train() runs at its end is skipped
    (subclass override of test_with_val) - evaluation belongs to the evaluation pipeline
  * feat_init.py is a script (parse_args([]), gpu 1); only its class definitions are executed
  * one run per (dataset, ratio, seed); original loops runs=10 inside one process
GDEM's GNN is NOT in the distillation loop (spectral objective), so no shared GNN is needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import, load_script_defs
from . import utils as U
from .ratios import FULL_EIGH_MAX_N, PUBLIC_TRAIN_SIZE, RATIO_DEFINITION, RATIOS

HERE = Path(__file__).parent
ORIG = HERE / "original"


class Distiller(BaseDistiller):
    name = "gdem"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"

    # method_kwargs: hparams={"distill":{...},"init":{...}}, feature_norm="auto|row|standard|none",
    #                work_dir="<cache dir>"
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def distill_raw(self, data, ratio, seed):
        kw = self.method_kwargs
        if kw.get("require_cuda", True):             # False only for CPU shim tests
            if not torch.cuda.is_available():
                raise RuntimeError("GDEM original code hard-codes .cuda(); a GPU is required.")
            dev = torch.device(self.device)       # "cuda" has no index -> set_device would fail
            torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
        n_syn_target = int(ratio * data.num_nodes)
        hp, src = U.resolve_hparams(data.name, n_syn_target, kw.get("hparams"), ORIG / "config",
                                    kw.get("donor"))
        hp_init, src_init = U.resolve_init_hparams(data.name, kw.get("hparams"), ORIG / "config", kw.get("donor"))
        import os
        work = kw.get("work_dir") or os.path.join(
            os.environ.get("GDE_DATA_ROOT", "/kaggle/working/data" if os.path.isdir("/kaggle/working")
                           else os.path.join(os.getcwd(), "data")), "gdem_work")

        with U.in_dir(work), isolated_import(ORIG, ["dataset", "utils", "agent"]) as m:
            ds, ut, ag = m.dataset, m.utils, m.agent
            gd = U.to_gdem_input(data, ds.Transd2Ind, kw.get("feature_norm", "auto"), seed)

            # ---- preprocess.py ------------------------------------------------------
            idx_lcc, ev_lcc, evec_lcc, spec = U.lcc_and_eigen(
                ds, ut, gd, data.name, kw.get("max_full_n", FULL_EIGH_MAX_N))
            idx_train_lcc, idx_map = ut.get_train_lcc(
                idx_lcc=idx_lcc, idx_train=gd.idx_train, y_full=gd.y_full,
                num_nodes=gd.num_nodes, num_classes=gd.num_classes)

            # ---- distill.py glue (spectral targets, computed on CPU like the original) --
            # project ratio is over ALL N nodes; the original's rate is over its labeled set:
            # rr = (n_syn + 0.5)/|labeled| makes int(|labeled| * rr) == n_syn exactly
            n_lab = len(gd.idx_train)
            if n_syn_target > n_lab:
                raise MethodConfigError(f"n_syn={n_syn_target} (ratio {ratio} of N={data.num_nodes}) exceeds the "
                                        f"{n_lab} labeled distillation nodes in mode {data.node_mode!r}")
            rr = (n_syn_target + 0.5) / n_lab
            args = U.make_args(hp, data.name, rr, seed)
            n_syn = int(n_lab * args.reduction_rate)
            if kw.get("hparams") is None:
                args.eigen_k = n_syn          # all tuned configs have eigen_k == n_syn
            args.eigen_k = min(args.eigen_k, n_syn, len(ev_lcc))   # truncated spectrum has <= 2*K eigenpairs
            eigenvals, eigenvecs = ut.get_syn_eigen(
                real_eigenvals=ev_lcc, real_eigenvecs=evec_lcc, eigen_k=args.eigen_k, ratio=args.ratio)
            co_x_trans_real = ut.get_subspace_covariance_matrix(eigenvecs, gd.x_full[idx_lcc])
            embed_sum = ut.get_embed_sum(eigenvals=eigenvals, eigenvecs=eigenvecs, x=gd.x_full[idx_lcc])
            embed_sum = embed_sum[idx_map, :]
            embed_mean_real = ut.get_embed_mean(embed_sum=embed_sum, label=gd.y_full[idx_train_lcc])

            gd = gd.cuda()
            eigenvals, co_x_trans_real, embed_mean_real = (
                eigenvals.cuda(), co_x_trans_real.cuda(), embed_mean_real.cuda())

            # ---- feat_init.py (class defs only) -> ./initial_feat/<ds>/x_init_<r>_<seed>.pt
            init_defs = load_script_defs(ORIG / "feat_init.py", "parser = argparse.ArgumentParser()")

            class InitAgent(init_defs["GraphAgent"]):
                def test_with_val(self, x_syn, y_syn):      # evaluation skipped, see module doc
                    return float("nan")
            InitAgent(args=U.make_args(hp_init, data.name, rr, seed), data=gd).train()

            # ---- distill.py agent ---------------------------------------------------
            class DistillAgent(ag.GraphAgent):
                def test_with_val(self, *a, **k):           # evaluation skipped, see module doc
                    return float("nan")
            agent = DistillAgent(args, gd)
            agent.train(eigenvals, co_x_trans_real, embed_mean_real)

            return {
                "x_syn": agent.x_syn.detach().cpu(), "y_syn": agent.y_syn.detach().cpu(),
                "eigenvals": eigenvals.detach().cpu(),
                "eigenvecs": agent.eigenvecs_syn.detach().cpu(),
                "hparams": {k: v for k, v in vars(args).items()},
                "hparams_init": hp_init, "n_syn": n_syn, "feat_norm": gd.feat_norm_info,
                "hp_source": src, "hp_init_source": src_init, "spectrum": spec,
                "eigen_k_used": int(args.eigen_k),
                "native_ratio": float(args.reduction_rate),
                "native_equiv_train_ratio": (n_syn / PUBLIC_TRAIN_SIZE[data.name]
                                             if data.name in PUBLIC_TRAIN_SIZE else None),
            }

    def to_pyg(self, raw, data):
        """Synthetic graph = dense weighted adjacency A' = I - U diag(lambda) U^T (eq. 10),
        i.e. ALREADY normalized: downstream GNNs must use it as is (original feeds it to the
        GCN without renormalizing). Features x_syn, labels y_syn; the spectral factors are kept."""
        U_, lam = raw["eigenvecs"], raw["eigenvals"]
        n = U_.size(0)
        adj = torch.eye(n) - U_ @ torch.diag(lam) @ U_.T
        ei = adj.nonzero(as_tuple=False).T.contiguous()
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei, edge_weight=adj[ei[0], ei[1]],
                   num_nodes=n)
        out.edge_weight_is_normalized = True
        out.eigenvals_syn, out.eigenvecs_syn = lam, U_
        out.feat_norm = raw["feat_norm"]          # real graph must be transformed identically downstream
        out.method_hparams = raw["hparams"]
        out.gdem_info = {"hparams_tuned": raw["hp_source"]["tuned"] and raw["hp_init_source"]["tuned"],
                         "hparams_source": raw["hp_source"]["source"],
                         "hparams_init_source": raw["hp_init_source"]["source"],
                         "eigen_k_used": raw["eigen_k_used"], "native_ratio": raw["native_ratio"],
                         "native_equiv_train_ratio": raw["native_equiv_train_ratio"],
                         "n_syn": raw["n_syn"], **raw["spectrum"]}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.gdem_info)
        info.update(out.gdem_info)
        return out
