"""Mini-batch DiffClus training for the FULL-graph clustering baseline on the big datasets (flickr, ogbn-arxiv, reddit, ogbn-products).

Why: DiffClus trains full-batch (one optimiser step = one pass over the whole graph, a dense candidate pool, pairwise gates). On graphs of
this size that does not fit. The distilled graphs are tiny and keep the original full-batch trainer; only `--full` on these datasets uses this.

Scheme (Cluster-GCN, Chiang et al. 2019, with stochastic multiple partitions): METIS splits the graph into P parts; every step takes a
random group of q parts, and the batch is the SUBGRAPH INDUCED by their union (edges between the chosen parts are restored). The batch is
treated exactly like a small full graph: both phases, the augmentations, the exact candidate pool (the authors' own exact KNN + diffusion,
O(b^2), b = batch nodes <= 20k = the authors' own exact/approximate switch), the dual gates, the diversity and smoothing terms all run on it
unchanged. Why not neighbour sampling: Phase 2 needs a node, its neighbours and its candidate partners in one batch, and the dual gates use
per-node similarity statistics over the candidates; partition batches keep neighbourhoods together, sampled batches mostly would not.
Dink-Net (Liu et al., ICML 2023), the scalable deep-graph-clustering reference, also trains on shuffled node mini-batches, but its losses are
batch-local by construction and its encoder aggregates without a learned multi-layer GCN; DiffClus' encoder and Phase 2 use graph structure.

What stays the same: the model, losses, gates, hyper-parameters, number of optimiser steps (epochs_p1 / epochs_p2: one "epoch" is still one
optimiser step, now on one batch instead of the whole graph), cluster-centre initialisation by KMeans on the embeddings of ALL nodes
(full-graph, memory-light inference of common/lightgnn.py), and the final embedding + KMeans of the task.
What differs (all recorded in the result under `minibatch`): batches see only nodes of their parts (BatchNorm statistics, gate statistics and
pool are per batch), a node is seen steps*batch/N times, and KMeans is fitted on a random subsample when N exceeds `kmeans_max_fit`.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch_geometric.utils import dropout_edge

from . import adapter
from .configs import AUTO_POOL_MAX_NODES

BIG = {"flickr", "ogbn-arxiv", "reddit", "ogbn-products"}


class MiniBatchError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ partition
def _csr(edge_index: torch.Tensor, n: int):
    """symmetric, duplicate- and self-loop-free CSR (xadj int32, adjncy int32) for METIS"""
    src, dst = edge_index[0].cpu(), edge_index[1].cpu()
    keep = src != dst
    code = torch.unique(src[keep] * n + dst[keep])
    src, dst = code // n, code % n
    code = torch.unique(torch.cat([code, dst * n + src]))
    src, dst = code // n, code % n
    xadj = torch.zeros(n + 1, dtype=torch.long)
    xadj[1:] = torch.cumsum(torch.bincount(src, minlength=n), 0)
    return xadj.numpy().astype(np.int32), dst.numpy().astype(np.int32)


def partition(edge_index, n, n_parts, seed=0, method="metis", cache_dir=None, key=""):
    """node -> part id (LongTensor). METIS via pymetis (pip install pymetis); cached on disk when cache_dir is given."""
    if n_parts <= 1:
        return torch.zeros(n, dtype=torch.long), {"method": "single", "seconds": 0.0}
    if method == "random":
        g = torch.Generator().manual_seed(seed)
        return torch.randperm(n, generator=g) % n_parts, {"method": "random", "seconds": 0.0}
    h = hashlib.md5(f"{key}|{n}|{edge_index.size(1)}|{int(edge_index[:, ::997].sum())}|{n_parts}|{seed}".encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"metis_{key}_{n_parts}_{h}.npy") if cache_dir else None
    if path and os.path.exists(path):
        return torch.from_numpy(np.load(path)).long(), {"method": "metis", "seconds": 0.0, "cached": path}
    try:
        import pymetis
    except ImportError as e:
        raise MiniBatchError("METIS partitioning needs pymetis: pip install pymetis (or set partition='random', which cuts far more "
                             "edges and is a weaker baseline)") from e
    t0 = time.time()
    xadj, adjncy = _csr(edge_index, n)
    try:
        opts = pymetis.Options(seed=int(seed))
        _, memb = pymetis.part_graph(int(n_parts), xadj=xadj, adjncy=adjncy, options=opts)
    except TypeError:
        _, memb = pymetis.part_graph(int(n_parts), xadj=xadj, adjncy=adjncy)
    part = torch.tensor(np.asarray(memb), dtype=torch.long)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, part.numpy())
    return part, {"method": "metis", "seconds": time.time() - t0, "cached": path}


class PartBatcher:
    """Batches = subgraphs induced by the union of q random parts. Edges are stored grouped by the part of their source node, so a batch
    only touches the slices of its own parts (cost ~ batch edges, not total edges)."""

    def __init__(self, edge_index, part, n_parts, q, seed):
        self.n, self.P, self.q = int(part.numel()), int(n_parts), max(1, min(int(q), int(n_parts)))
        self.rng = np.random.default_rng(seed)
        ei = edge_index.cpu()
        ps = part[ei[0]]
        order = torch.argsort(ps, stable=True)
        self.src, self.dst = ei[0][order], ei[1][order]
        self.eptr = torch.zeros(self.P + 1, dtype=torch.long)
        self.eptr[1:] = torch.cumsum(torch.bincount(ps, minlength=self.P), 0)
        norder = torch.argsort(part, stable=True)
        self.nodes = norder
        self.nptr = torch.zeros(self.P + 1, dtype=torch.long)
        self.nptr[1:] = torch.cumsum(torch.bincount(part, minlength=self.P), 0)
        self.part = part
        self._queue = []
        self.trimmed = 0
        self.intra_edge_frac = float((ps == part[ei[1]]).float().mean()) if ei.size(1) else 1.0

    def next_parts(self):
        if len(self._queue) < self.q:                           # a fresh shuffled pass over all parts: every node is seen once per pass
            self._queue += self.rng.permutation(self.P).tolist()
        take, self._queue = self._queue[:self.q], self._queue[self.q:]
        return take

    def build(self, parts, dev):
        nodes = torch.cat([self.nodes[self.nptr[p]:self.nptr[p + 1]] for p in parts]).sort().values
        lut = torch.full((self.n,), -1, dtype=torch.long)
        lut[nodes] = torch.arange(nodes.numel())
        s = torch.cat([self.src[self.eptr[p]:self.eptr[p + 1]] for p in parts])
        d = torch.cat([self.dst[self.eptr[p]:self.eptr[p + 1]] for p in parts])
        ls, ld = lut[s], lut[d]
        keep = (ls >= 0) & (ld >= 0)
        ei = torch.stack([ls[keep], ld[keep]])
        return nodes.to(dev), ei.to(dev)

    def next_batch(self, dev, max_edges=None):
        """Next batch; if the induced subgraph has more than max_edges edges (dense graphs such as Reddit: GNN memory is ~ edges x hidden),
        the later half of its parts is put back at the front of the queue and the batch is rebuilt, until it fits (or one part is left).
        Every part is still visited once per pass; only the batch composition changes."""
        parts = self.next_parts()
        while True:
            nodes, ei = self.build(parts, "cpu")
            if max_edges is None or ei.size(1) <= max_edges or len(parts) == 1:
                break
            k = max(1, len(parts) // 2)
            self._queue = parts[k:] + self._queue
            parts = parts[:k]
            self.trimmed += 1
        return nodes.to(dev), ei.to(dev), len(parts)


# ------------------------------------------------------------------------------------------------ training
def fit_centres(Z, k, seed, n_init, max_fit):
    """KMeans(n_init) on all rows, or on a seeded random subsample of max_fit rows when there are more (then every row is assigned
    to the nearest fitted centre). Returns (kmeans, fit_rows)."""
    n = Z.shape[0]
    if n > max_fit:
        idx = np.random.default_rng(seed).choice(n, max_fit, replace=False)
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z[idx]), int(max_fit)
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z), int(n)


def train_model_minibatch(orig, WModel, x, batcher, ops, n_clusters, seed, hp, epochs_p1, epochs_p2, n_layers, dev,
                          kmeans_n_init=10, kmeans_max_fit=300_000, max_batch_edges=None):
    """Same steps as adapter.train_model (= original train_diffclus), each on a partition batch. x: all node features on dev."""
    orig.utils.set_seed(seed)
    batcher.rng = np.random.default_rng(seed)
    batcher._queue = []
    batcher.trimmed = 0
    model = WModel(in_dim=x.size(1), hidden_dim=hp["hidden_dim"], n_clusters=n_clusters, n_layers=n_layers, momentum=hp["momentum"],
                   temp=hp["temp"], coassign_floor_mult=hp["coassign_floor_mult"], neighbor_weight=hp["neighbor_weight"]).to(dev)

    def aug(xb, eib, p_e, p_f):
        new_ei = dropout_edge(eib, p=p_e)[0] if p_e > 0 else eib
        if p_f > 0:
            fm = torch.empty(xb.size(1), device=dev).uniform_(0, 1) < p_f
            new_x = xb.clone()
            new_x[:, fm] = 0.0
        else:
            new_x = xb
        return new_x, new_ei

    stats = {"batch_nodes": [], "batch_edges": [], "pool_edges": []}

    def batch():
        nodes, eib, _ = batcher.next_batch(dev, max_batch_edges)
        stats["batch_nodes"].append(int(nodes.numel()))
        stats["batch_edges"].append(int(eib.size(1)))
        return x[nodes], eib

    opt1 = torch.optim.Adam(model.trainable_parameters(), lr=hp["lr_p1"], weight_decay=1e-5)
    t0 = time.time()
    for _ in range(epochs_p1):
        xb, eib = batch()
        model.train()
        x1, ei1 = aug(xb, eib, hp["drop_edge_p_1"], hp["drop_feat_p_1"])
        x2, ei2 = aug(xb, eib, hp["drop_edge_p_2"], hp["drop_feat_p_2"])
        opt1.zero_grad()
        loss = model.phase1_loss(x1, ei1, x2, ei2)
        loss.backward()
        opt1.step()
        model.update_target(hp["momentum"])
    t_p1 = time.time() - t0
    model.eval()
    with torch.no_grad():
        h0 = model.embed_real(x, ops)                                # all nodes, memory-light, GCN-normalised
    Z0 = F.normalize(h0, dim=-1).cpu().numpy()
    km, fit_rows = fit_centres(Z0, n_clusters, seed, kmeans_n_init, kmeans_max_fit)
    c = km.cluster_centers_
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
    model.cluster_centers.data = torch.tensor(c, dtype=torch.float32, device=dev)
    opt2 = torch.optim.Adam([
        {"params": model.online_encoder.parameters(), "lr": hp["lr_p2"] * 0.05, "weight_decay": 1e-5},
        {"params": [model.cluster_centers], "lr": hp["lr_p2"], "weight_decay": 0.0}])
    last, t1 = {}, time.time()
    for _ in range(epochs_p2):
        xb, eib = batch()
        kind = "exact" if xb.size(0) <= AUTO_POOL_MAX_NODES else "approx"
        cand, pinfo = adapter.build_pool(orig, xb, eib, None, xb.size(0), dev, hp, kind, False)   # authors' pool, per batch
        stats["pool_edges"].append(int(pinfo["pool_edges"]))
        model.train()
        loss2, last = model.phase2_loss(xb, eib, cand, None)
        opt2.zero_grad()
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(model.online_encoder.parameters(), max_norm=0.5)
        opt2.step()
        model.update_target(hp["momentum"])
    model.eval()
    mean = lambda v: float(np.mean(v)) if v else None
    n_all = x.size(0)
    info = {"steps_p1": epochs_p1, "steps_p2": epochs_p2, "mean_batch_nodes": mean(stats["batch_nodes"]),
            "mean_batch_edges": mean(stats["batch_edges"]), "max_batch_edges_seen": max(stats["batch_edges"]),
            "max_batch_edges_budget": max_batch_edges, "batches_trimmed": batcher.trimmed, "mean_pool_edges": mean(stats["pool_edges"]),
            "pool_kind": "exact" if (mean(stats["batch_nodes"]) or 0) <= AUTO_POOL_MAX_NODES else "approx",
            "passes_over_nodes_p1": epochs_p1 * (mean(stats["batch_nodes"]) or 0) / n_all,
            "kmeans_init_fit_rows": fit_rows, "seconds_p1": t_p1, "seconds_p2": time.time() - t1}
    return model, last, info
