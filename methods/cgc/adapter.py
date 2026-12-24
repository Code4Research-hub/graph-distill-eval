"""CGC (Gao et al., WWW 2025, "Rethinking and Accelerating Graph Condensation: A Training-Free Approach with Class Partition") adapter.

Original code lives UNTOUCHED in ./original (repo XYGaoG/CGC, commit 08ff04d). Only the graph-generating variant (generate_adj=1) is
run; CGC-X (identity adjacency, structure-free) is out of scope for the project.

CGC is training-free: propagate (conv_graph_multi), fit a least-squares classifier on the labelled nodes (linear_model), assess/augment
(data_assessment), cluster each class (mask_generation_conf, faiss spectral), aggregate (spmm), threshold cosine similarity into A'
(get_adj) and solve X' in closed form (get_feature). main.py is a script, so the adapter re-states its condensation lines and calls the
ORIGINAL functions for every step. What the adapter does itself (glue only):
  * data: the common PyG graph (all nodes' features and edges; labels of data.distill_mask only; every other label is replaced by 0
    before CGC sees it, and a test checks that scrambling them changes nothing). The authors' inductive Flickr/Reddit setting
    (condense the train sub-graph) is NOT used: transductive, like the other methods of this project.
  * feature space: the authors' own per dataset (raw features; standardised on arxiv/Reddit), stored as feat_norm so the real graph is
    transformed identically at evaluation. The cosine threshold adj_T lives in this space.
  * budget: n_syn = int(r*N) is turned into the rate n_syn/(#distillation nodes) and passed to the original generate_labels_syn, with
    dataset_name 'generic' so the original ratio_transfer passes the number through (it returns None for cora/citeseer/arxiv at an
    unlisted ratio). The original class allocation is unchanged (class share, minimum 1, largest class takes the remainder).
  * hyper-parameters (adj_T, alpha, tau, aug_ratio): the authors' hyperpara() row of the closest native ratio of the same dataset
    (flagged borrowed unless within 10 %), parser defaults for datasets without a row (flagged); the GCN-training entries are unused.
Reported, NOT fixed (see DOCUMENTATION.md): get_feature uses three propagation steps of A' where the paper writes K = 2; augmented nodes
are drawn from the 1-hop features; empty clusters become all-zero rows; edges come from a threshold and can be few or none.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from common.features import fit_feature_norm
from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from . import utils as U
from .ratios import AUTHOR_NAME, RATIOS, RATIO_DEFINITION, feature_mode, AUTHOR_LOADER

HERE = Path(__file__).parent
ORIG = HERE / "original"
STUBS = ["gdown", "ogb", "ogb.nodeproppred"]            # imported at module level by scr/module.py, never used on our path
ATTR_STUBS = {"torch_geometric.datasets": ["CoraFull", "Reddit2", "Flickr", "Planetoid", "Reddit", "WikipediaNetwork"]}


def _need_faiss():
    try:
        import faiss  # noqa: F401
    except ImportError as e:
        raise MethodConfigError("CGC needs faiss (clustering_fast). Install it: pip install faiss-cpu") from e


class Distiller(BaseDistiller):
    name = "cgc"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"       # training-free: propagation, least squares, clustering, closed form; the authors' GCN is evaluation only

    # method_kwargs: hparams={adj_T,alpha,tau,aug_ratio} (overrides), feature_mode="auto|none|standard|row"
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def distill_raw(self, data, ratio, seed):
        _need_faiss()
        n_syn = int(ratio * data.num_nodes)
        dev = torch.device(self.device)
        mode = self.method_kwargs.get("feature_mode", "auto")
        mode = feature_mode(data.name) if mode == "auto" else mode
        finfo = fit_feature_norm(data.x, mode, data.distill_mask)
        from common.features import apply_feature_norm
        x = apply_feature_norm(data.x, finfo).float()
        train = data.distill_mask.clone()
        y = data.y.clone()
        y[~train] = 0                                           # held-out labels never reach CGC
        counts = torch.bincount(y[train], minlength=data.num_classes)
        if int((counts == 0).sum()) > 0:
            raise MethodConfigError(f"class(es) {(counts == 0).nonzero().flatten().tolist()} have no distillation node; the original "
                                    f"generate_labels_syn would raise a KeyError")
        n_train = int(train.sum())
        t0 = time.time()
        with isolated_import(ORIG, ["scr.utils", "scr.para"], stubs=STUBS, attr_stubs=ATTR_STUBS) as m:
            hp, hp_src = U.resolve_hparams(data.name, n_syn, getattr(m, "scr.para"), self.method_kwargs.get("hparams"))
            np.random.seed(seed); torch.manual_seed(seed)
            from types import SimpleNamespace
            a = SimpleNamespace(dataset_name="generic", ratio=(n_syn + 0.5) / n_train, num_class=int(data.num_classes), device=str(dev),
                                kernel="gcn", conv_depth=2, clustering="spectral", generate_adj=1, **hp)
            g = Data(x=x.to(dev), y=y.to(dev), edge_index=data.edge_index.to(dev), train_mask=train.to(dev))
            ut = getattr(m, "scr.utils")
            a, label_cond = ut.generate_labels_syn(a, g)
            budget = [int(b) for b in a.budget_cla]
            if min(budget) < 1 or sum(budget) != n_syn:
                raise MethodConfigError(f"class budget {budget} (sum {sum(budget)}) cannot realise n_syn={n_syn}; the largest class "
                                        f"takes the remainder in the original allocation")
            H = ut.conv_graph_multi(a, g)
            W = ut.linear_model(a, H, g, None)
            H_aug, y_aug, conf = ut.data_assessment(a, g, W, H)
            per_class = torch.bincount(y_aug.cpu(), minlength=int(data.num_classes)).tolist()
            if any(b > c for b, c in zip(budget, per_class)):
                raise MethodConfigError(f"a class has fewer (augmented) training embeddings {per_class} than its budget {budget}")
            M = ut.mask_generation_conf(H_aug, y_aug, a, "spectral", conf).coalesce()
            rows = torch.unique(M.indices()[0]).numel()
            h = torch.spmm(M.to(dev), H_aug.to(dev))
            adj = ut.get_adj(h, a.adj_T)
            xs = ut.get_feature(adj, h, a.alpha)
        stats = U.graph_stats(adj.cpu(), h.cpu())
        return {"x_syn": xs.detach().cpu(), "y_syn": label_cond.cpu(), "adj": adj.cpu(), "feat_norm": finfo, "hparams": hp,
                "hp_source": hp_src, "n_syn": n_syn, "budget": budget, "class_counts": counts.tolist(),
                "n_augmented": int(len(H_aug) - n_train), "empty_clusters": int(n_syn - rows),
                "graph": stats, "seconds_distill": time.time() - t0, "feature_mode": mode,
                "author_loader": data.name in AUTHOR_LOADER,
                "native_ratio": float(a.ratio), "rate_over_distill_nodes": float(a.ratio)}

    def to_pyg(self, raw, data):
        adj = raw["adj"]
        ei = adj.nonzero(as_tuple=False).t().contiguous()
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei, num_nodes=adj.size(0))
        out.edge_weight_is_normalized = False        # binary adjacency; GCNConv normalises it (as the authors' evaluation does)
        out.edge_directed = False
        # X' is the UN-propagated input (A'^K X' ~ H'), the space of the real X: no propagation of the real features at evaluation
        out.feat_norm = {**raw["feat_norm"], "gcf_hops": 0}
        out.method_hparams = raw["hparams"]
        out.cgc_info = {"hparams": raw["hparams"], "hparams_tuned": raw["hp_source"]["tuned"], "hparams_source": raw["hp_source"],
                        "feature_mode": raw["feature_mode"], "feature_mode_is_authors": raw["author_loader"],
                        "class_budget": raw["budget"], "distill_class_counts": raw["class_counts"],
                        "n_augmented_nodes": raw["n_augmented"], "empty_clusters": raw["empty_clusters"],
                        "graph": raw["graph"], "no_edges": raw["graph"]["undirected_edges"] == 0,
                        "variant": "CGC with graph generation (generate_adj=1), spectral class partition (faiss)",
                        "propagation_steps_in_get_feature": 3, "paper_K": 2, "seconds_distill": raw["seconds_distill"]}
        out.native_ratio = raw["native_ratio"]
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.cgc_info, native_ratio=out.native_ratio)
        info.update(out.cgc_info, native_ratio=out.native_ratio)
        return out
