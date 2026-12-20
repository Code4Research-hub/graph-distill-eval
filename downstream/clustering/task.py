"""Node clustering with Dink-Net (Liu et al., ICML 2023), original code in original_dinknet/ (verbatim).

Pipeline per evaluation seed (all label-free, exactly the original two stages):
  1. pre-train DinkNet with the discrimination loss only (pretrain.py loop), then initialise the cluster centres
     with sklearn KMeans(n_init=20) on the embeddings (the original's `clustering(finetune=False, cuda=False)`);
  2. fine-tune with the clustering (dilation + shrink) + tradeoff*discrimination loss (main.py loop).
Distilled graph: both stages train on the distilled graph; then the REAL graph is embedded with the trained encoder
and each real node is assigned to the nearest learned centre. Full-graph baseline: both stages train on the real graph.
Scores: ACC / NMI / ARI / macro-F1 on the held-out nodes only (labels used only for scoring), plus modularity of the
assignment on the whole real graph (label-free).

Differences from the original scripts (on purpose): the original selects the epoch with the best ACC against the TRUE
labels in both stages and starts from the shipped pretrained models/*.pt (trained on the full real graphs: leakage).
Here: last epoch, no shipped weights, all training on the graph being evaluated. kmeans via sklearn (no libKMCUDA).
Full-batch only (no DGL neighbour sampling): big graphs may OOM, reported as OOM.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from common.features import apply_feature_norm, default_mode, fit_feature_norm
from common.isolate import isolated_import
from ..base import (EvalError, check_same_node_sets, heldout_test_nodes, is_oom, oom_result, register)
from .configs import DinkConfig, get_config
from .metrics import cluster_metrics, modularity

ORIG = Path(__file__).parent / "original_dinknet" / "pretrain"
STUBS = ["dgl", "dgl.function", "dgl.nn", "dgl.nn.pytorch", "libKMCUDA", "wandb", "munkres"]   # imported at module level, unused here


@dataclass
class ClusteringConfig:
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4)
    allow_leaky: bool = False
    tradeoff: float = 1e-10          # original default
    overrides: dict = field(default_factory=dict)   # any DinkConfig field, e.g. {"pre_epochs": 50}
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _norm_adj(edge_index, edge_weight, n, already_normalized):
    if already_normalized:                         # e.g. GDEM: use the adjacency as is
        ei, ew = edge_index, edge_weight
    else:                                          # D^-1/2 (A+I) D^-1/2, as the original load_data
        ei, ew = gcn_norm(edge_index, edge_weight, n, add_self_loops=True)
    return torch.sparse_coo_tensor(ei, ew.float(), (n, n)).coalesce()


def _graph(x, edge_index, edge_weight, n, already_normalized, dev):
    return x.float().unsqueeze(0).to(dev), _norm_adj(edge_index, edge_weight, n, already_normalized).to(dev)


def _train_dink(m, x, adj, n_cluster, dc: DinkConfig, cfg: ClusteringConfig, seed):
    m.utils.setup_seed(seed)
    dev = x.device
    model = m.model.DinkNet(n_in=x.size(-1), n_h=dc.hid_units, n_cluster=n_cluster, tradeoff=cfg.tradeoff,
                            activation="prelu").to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=dc.pre_lr)
    for _ in range(dc.pre_epochs):                                  # stage 1: pretrain.py loop
        model.train()
        opt.zero_grad()
        loss, _ = model.cal_loss(x, adj, finetune=False)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():                                           # sets cluster_center from KMeans(n_init=20)
        model.clustering(x, adj, finetune=False, cuda=False)
    opt = torch.optim.Adam(model.parameters(), lr=dc.ft_lr)
    for _ in range(dc.ft_epochs):                                   # stage 2: main.py loop
        model.train()
        opt.zero_grad()
        loss, _ = model.cal_loss(x, adj)
        loss.backward()
        opt.step()
    model.eval()
    return model


def _summ(runs):
    out = {"runs": runs}
    for k in ("acc", "nmi", "ari", "f1", "modularity"):
        a = np.array([r[k] for r in runs])
        out[k + "_mean"], out[k + "_std"] = float(a.mean()), float(a.std())
    return out


@register("clustering")
class NodeClustering:
    name = "clustering"

    def _run(self, train_gr, real, test_idx, base, cfg):
        dc0, source = get_config(real.name)
        dc = DinkConfig(**{**asdict(dc0), **cfg.overrides})
        base.update(config_source=source if not cfg.overrides else source + "+overrides",
                    config_tuned=(source == "original" and not cfg.overrides), dink_config=asdict(dc),
                    model="DinkNet (non-DGL, 1 GCN layer, spmm)")
        n_cluster = real.num_classes
        dev = cfg.device
        t0 = time.time()
        runs = []
        try:
            real_x = apply_feature_norm(real.x, base["_info"])
            rx, radj = _graph(real_x, real.edge_index, None, real.num_nodes, False, dev)
            if train_gr is None:                                    # full-graph baseline: train on the real graph
                tx, tadj = rx, radj
            else:
                tx, tadj = train_gr(dev)
            if tx.size(1) < n_cluster:
                raise EvalError(f"training graph has {tx.size(1)} nodes < {n_cluster} clusters")
            y = real.y.numpy()
            tn = test_idx.numpy()
            with isolated_import(ORIG, ["model", "utils"], stubs=STUBS,
                                 attr_stubs={"ogb.nodeproppred": ["DglNodePropPredDataset"]}) as m:
                for s in cfg.eval_seeds:
                    model = _train_dink(m, tx, tadj, n_cluster, dc, cfg, s)
                    with torch.no_grad():
                        y_hat = model.clustering(rx, radj)          # nearest learned centre for every real node
                    sc = cluster_metrics(y[tn], y_hat[tn])
                    sc["modularity"] = modularity(real.edge_index, torch.from_numpy(y_hat), real.num_nodes)
                    sc["seed"] = s
                    runs.append(sc)
                    del model
        except EvalError:
            raise
        except Exception as e:
            if is_oom(e):
                return oom_result({k: v for k, v in base.items() if k != "_info"}, e)
            raise
        base.pop("_info")
        return {**base, "status": "ok", "seconds": time.time() - t0, "scores": _summ(runs)}

    def _base(self, real, cfg, test_idx):
        return {"task": "clustering", "dataset": real.name, "node_mode": real.node_mode,
                "heldout_hash": real.meta["heldout_hash"], "num_scored": int(test_idx.numel()),
                "n_clusters": real.num_classes, "leaky": bool(real.node_mode == "all"),
                "protocol": "last epoch, no shipped pretrained weights, scored on held-out nodes"}

    def run_distilled(self, distilled, real, cfg: ClusteringConfig = ClusteringConfig()):
        check_same_node_sets(distilled, real)
        test_idx = heldout_test_nodes(real, cfg.allow_leaky)
        meta = distilled.meta
        base = self._base(real, cfg, test_idx)
        base.update(kind="distilled", method=meta.get("method"), ratio=meta.get("ratio"),
                    distill_seed=meta.get("seed"), syn_nodes=int(distilled.x.size(0)),
                    syn_edges=int(distilled.edge_index.size(1)))
        info = getattr(distilled, "feat_norm", None)
        if info is None:
            info = fit_feature_norm(real.x, default_mode(real.name), real.distill_mask)
            base["feat_norm_warning"] = "distilled graph carries no feat_norm; used dataset default"
        base["feat_norm"], base["_info"] = info["mode"], info
        normalized = bool(getattr(distilled, "edge_weight_is_normalized", False))

        def train_gr(dev):
            return _graph(distilled.x, distilled.edge_index, getattr(distilled, "edge_weight", None),
                          distilled.x.size(0), normalized, dev)
        return self._run(train_gr, real, test_idx, base, cfg)

    def run_full(self, real, cfg: ClusteringConfig = ClusteringConfig(), feat_norm: str = "auto"):
        test_idx = heldout_test_nodes(real, cfg.allow_leaky)
        base = self._base(real, cfg, test_idx)
        mode = default_mode(real.name) if feat_norm == "auto" else feat_norm
        base.update(kind="full_graph", method="full", ratio=1.0, feat_norm=mode,
                    _info=fit_feature_norm(real.x, mode, real.distill_mask))
        return self._run(None, real, test_idx, base, cfg)
