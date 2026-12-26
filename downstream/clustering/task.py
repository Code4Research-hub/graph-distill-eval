"""Node clustering with DiffClus (Panigrahi et al., CODS YRS 2026; the user's own method), original code in
original_diffclus/ (verbatim), glue in adapter.py.

Per evaluation seed, all label-free (the original's pipeline): Phase 1 BYOL pretraining -> KMeans centre init -> Phase 2
dual-gated refinement, on the TRAINING graph (the distilled graph, or the real graph for the full-graph baseline).
Then the REAL graph is embedded with the trained encoder:
  primary    : KMeans(n_init=10, random_state=seed) on the L2-normalised real-graph embeddings of ALL real nodes (this is the
               original's final step, `evaluate_clustering`), scored on the held-out nodes only;
  secondary  : nearest LEARNED centre (argmax of the trained soft assignment), i.e. centres learned on the distilled graph
               are transferred. Reported under `scores_centre`.
Scores: ACC / NMI / ARI / macro-F1 (Hungarian) on the held-out nodes (labels used only here) + modularity of the assignment
on the whole real graph (label-free). Last epoch, no checkpoint selection (as the original).

Honest caveats, also stored in each result: tuned settings exist for 7 datasets and were tuned on FULL real graphs, not on
distilled ones; the four big datasets use the extrapolated values of configs.py (config_tuned=False, config_extrapolated=True). Full-batch: big graphs may OOM (reported as OOM). The exact
candidate pool is O(n^2): `pool="auto"` uses the authors' approximate pool above 20k training nodes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from common.lightgnn import RealOps, get_ops
from common.features import apply_feature_norm, default_mode, fit_feature_norm
from ..base import (EvalError, check_same_node_sets, heldout_test_nodes, is_oom, oom_result, register)
from . import adapter, minibatch
from .configs import AUTO_POOL_MAX_NODES, EPOCHS_P1, EPOCHS_P2, N_LAYERS, get_config
from .metrics import cluster_metrics, modularity


@dataclass
class ClusteringConfig:
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4)
    allow_leaky: bool = False
    pool: str = "auto"                    # auto | exact | approx
    push_top_m: int = 32                  # approx pool only (original default)
    epochs_p1: int = EPOCHS_P1
    epochs_p2: int = EPOCHS_P2
    n_layers: int = N_LAYERS
    overrides: dict = field(default_factory=dict)   # any hpo key, e.g. {"hidden_dim": 64, "knn_k": 5}
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    light_inference: bool = True          # real-graph embedding as sparse products (common/lightgnn.py), same maths, no per-edge vectors
    minibatch: str = "auto"               # --full only: auto = partition mini-batches on flickr/ogbn-arxiv/reddit/ogbn-products, off, on (any dataset)
    batch_nodes: int = 20_000             # nodes per mini-batch (<= 20k keeps the authors' exact candidate pool)
    parts_per_batch: int = 4              # parts per batch (stochastic multiple partitions); part size = batch_nodes / parts_per_batch
    max_batch_edges: int = 1_500_000      # edge budget per batch (dense graphs, e.g. Reddit: GNN memory ~ edges x hidden); None = no cap
    partition: str = "metis"              # metis (pip install pymetis) | random
    partition_cache: str = "partitions"
    kmeans_max_fit: int = 300_000         # KMeans (centre init and final) is fitted on a subsample above this many nodes


_CHECKED = set()


def _summ(runs, prefix=""):
    out = {"runs": runs}
    for k in ("acc", "nmi", "ari", "f1", "modularity"):
        a = np.array([r[k] for r in runs])
        out[k + "_mean"], out[k + "_std"] = float(a.mean()), float(a.std())
    return out


@register("clustering")
class NodeClustering:
    name = "clustering"

    def _run(self, train_gr, real, test_idx, base, cfg):
        t0 = time.time()
        try:
            with adapter.load_original() as orig:
                hp0, source = get_config(real.name, orig.hpo)
                hp = {**hp0, **cfg.overrides}
                base.update(config_source=source if not cfg.overrides else source + "+overrides",
                            config_tuned=(source == "original" and not cfg.overrides),
                            config_extrapolated=source.startswith("extrapolated"), hp=hp,
                            epochs=[cfg.epochs_p1, cfg.epochs_p2], n_layers=cfg.n_layers,
                            hp_caveat="tuned on full real graphs, not on distilled graphs")
                if real.name in ("physics", "pubmed") and source == "original":
                    base["hp_warning"] = "physics/pubmed share 4 identical values in the authors' file (unconfirmed)"
                dev = torch.device(cfg.device)
                n_cluster = real.num_classes
                real_x = apply_feature_norm(real.x, base["_info"], real.edge_index).float().to(dev)
                real_ei = real.edge_index.to(dev)
                ops = get_ops(real.edge_index, real.num_nodes, dev) if cfg.light_inference else None
                if train_gr is None:                                       # full-graph baseline
                    tx, tei, tew, normalized = real_x, real_ei, None, False
                else:
                    tx, tei, tew, normalized = train_gr(dev)
                n = tx.size(0)
                if n < n_cluster:
                    raise EvalError(f"training graph has {n} nodes < {n_cluster} clusters")
                if tew is not None:
                    base["neg_weight_frac"] = float((tew < 0).float().mean())
                    base["weights_normalized"] = bool(normalized)
                use_mb = train_gr is None and (cfg.minibatch == "on" or (cfg.minibatch == "auto" and real.name in minibatch.BIG))
                if use_mb and ops is None:
                    raise EvalError("mini-batch training embeds the whole real graph and needs light_inference=True")
                W = adapter.make_model_class(orig)
                if use_mb:
                    q = max(1, min(cfg.parts_per_batch, cfg.batch_nodes))
                    n_parts = max(1, int(np.ceil(n / max(cfg.batch_nodes / q, 1))))
                    part, pinf = minibatch.partition(real.edge_index, n, n_parts, 0, cfg.partition, cfg.partition_cache, real.name)
                    batcher = minibatch.PartBatcher(real.edge_index, part, n_parts, q, 0)
                    base["minibatch"] = {"scheme": "Cluster-GCN style: METIS parts, batch = subgraph induced by a random union of "
                                                   f"{batcher.q} parts", "n_parts": n_parts, "parts_per_batch": batcher.q,
                                         "partition": pinf, "intra_part_edge_fraction": batcher.intra_edge_frac,
                                         "epoch_means": "one optimiser step on one batch (the original's epoch is one step on the whole graph)",
                                         "tuned_for_this_batching": False}
                    cand = None
                else:
                    kind = cfg.pool if cfg.pool != "auto" else ("exact" if n <= AUTO_POOL_MAX_NODES else "approx")
                    cand, pinfo = adapter.build_pool(orig, tx, tei, tew, n, dev, hp, kind, normalized, cfg.push_top_m)
                    base["pool_info"] = pinfo
                y = real.y.numpy()
                tn = test_idx.numpy()
                runs_k, runs_c = [], []
                for s in cfg.eval_seeds:
                    if use_mb:
                        model, last, mbi = minibatch.train_model_minibatch(orig, W, tx, batcher, ops, n_cluster, s, hp, cfg.epochs_p1,
                                                                           cfg.epochs_p2, cfg.n_layers, dev, 10, cfg.kmeans_max_fit,
                                                                           cfg.max_batch_edges)
                        base["minibatch"].update(mbi)
                    else:
                        model, last = adapter.train_model(orig, W, tx, tei, tew, cand, n_cluster, s, hp, cfg.epochs_p1,
                                                          cfg.epochs_p2, cfg.n_layers, dev, normalized)
                    with torch.no_grad():
                        if ops is not None and id(ops) not in _CHECKED:   # once per graph: light == PyG on a small subgraph
                            RealOps.verify(lambda sub, xs: model.embed_real(xs, sub), lambda xs, ei: model.embed_real(xs, ei),
                                           real_x[:400], real_ei, real.num_nodes, real_x.device)
                            _CHECKED.add(id(ops))
                        h = model.embed_real(real_x, ops if ops is not None else real_ei)   # real graph, its own (unweighted) GCN norm
                        centre = model.soft_assignment(h).argmax(-1).cpu().numpy()
                    Z = F.normalize(h, dim=1).cpu().numpy()
                    km, fit_rows = minibatch.fit_centres(Z, n_cluster, s, 10, cfg.kmeans_max_fit)
                    kmeans = km.labels_ if fit_rows == Z.shape[0] else km.predict(Z)        # == fit_predict when fitted on all rows
                    base["kmeans_fit_rows"] = fit_rows
                    for runs, pred in ((runs_k, kmeans), (runs_c, centre)):
                        sc = cluster_metrics(y[tn], pred[tn])
                        sc["modularity"] = modularity(real.edge_index, torch.from_numpy(pred), real.num_nodes)
                        sc["seed"] = s
                        sc["n_pos_last"] = last.get("n_pos")
                        runs.append(sc)
                    del model
        except EvalError:
            raise
        except Exception as e:
            if is_oom(e):
                return oom_result({k: v for k, v in base.items() if k != "_info"}, e)
            raise
        base.pop("_info")
        return {**base, "status": "ok", "seconds": time.time() - t0, "scores": _summ(runs_k),
                "scores_centre": _summ(runs_c)}

    def _base(self, real, cfg, test_idx):
        return {"task": "clustering", "clusterer": "diffclus", "dataset": real.name, "node_mode": real.node_mode,
                "heldout_hash": real.meta["heldout_hash"], "num_scored": int(test_idx.numel()),
                "n_clusters": real.num_classes, "leaky": bool(real.node_mode == "all"),
                "protocol": "train on given graph, embed real graph, KMeans on real embeddings (primary) / learned "
                            "centres (secondary); last epoch; scored on held-out nodes"}

    def run_distilled(self, distilled, real, cfg: ClusteringConfig = ClusteringConfig()):
        check_same_node_sets(distilled, real)
        test_idx = heldout_test_nodes(real, cfg.allow_leaky)
        meta = distilled.meta
        base = self._base(real, cfg, test_idx)
        base.update(kind="distilled", method=meta.get("method"), ratio=meta.get("ratio"),
                    distill_seed=meta.get("seed"), syn_nodes=int(distilled.x.size(0)),
                    syn_edges=int(distilled.edge_index.size(1)),
                    size=meta.get("size"), byte_ratio=meta.get("byte_ratio"))
        info = getattr(distilled, "feat_norm", None)
        if info is None:
            info = fit_feature_norm(real.x, default_mode(real.name), real.distill_mask)
            base["feat_norm_warning"] = "distilled graph carries no feat_norm; used dataset default"
        base["feat_norm"], base["_info"] = info["mode"], info
        normalized = bool(getattr(distilled, "edge_weight_is_normalized", False))
        ew0 = getattr(distilled, "edge_weight", None)

        def train_gr(dev):
            ew = None if ew0 is None else ew0.float().to(dev)
            return distilled.x.float().to(dev), distilled.edge_index.to(dev), ew, normalized
        return self._run(train_gr, real, test_idx, base, cfg)

    def run_full(self, real, cfg: ClusteringConfig = ClusteringConfig(), feat_norm: str = "auto"):
        test_idx = heldout_test_nodes(real, cfg.allow_leaky)
        base = self._base(real, cfg, test_idx)
        mode = default_mode(real.name) if feat_norm == "auto" else feat_norm
        base.update(kind="full_graph", method="full", ratio=1.0, feat_norm=mode,
                    _info=fit_feature_norm(real.x, mode, real.distill_mask))
        return self._run(None, real, test_idx, base, cfg)
