"""Glue between our PyG graphs and the ORIGINAL DiffClus code (original_diffclus/, untouched).

Why a re-statement of the training loop: the original `train_diffclus` returns only embeddings and throws the model
away, but evaluating a distilled graph needs the TRAINED encoder (to embed the real graph). It also drops edge weights
(GCNConv gets only `edge_index`, `dropout_edge`'s mask is discarded), which GDEM-style dense weighted graphs need.
`train_model` below is the same sequence of operations and random-number draws as `train_diffclus`; with no edge weights it
returns bit-identical embeddings (tests/test_clustering.py checks this against the original function). Model, losses, gates,
pool code and KMeans are the original's; only these are changed, and only when edge weights are present:
  * encoder: conv(x, edge_index, edge_weight); if the weights already ARE the normalized propagation operator
    (`edge_weight_is_normalized`, e.g. GDEM) GCNConv(normalize=False), i.e. no second normalization and no extra self loop;
  * Phase-1 edge dropout keeps each kept edge's weight (the original discards the mask);
  * smoothing loss: weighted neighbour sum / weighted degree instead of count (literal weighted mean; negative sums are
    clamped by the original's own `clamp(min=1e-8)`);
  * pool diffusion: z <- (1-a) T z + a x with T = the operator itself when normalized, else D^-1(A_w+I); KNN and union with
    the edge support are the original functions. Weights < 0 are reported (`neg_weight_frac`).
Small-graph guard: the original `topk(knn_k)` crashes when knn_k >= n, so knn_k is capped at n-1 (recorded as
`knn_k_effective`). Nothing else about the algorithm is changed.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch_geometric.utils import dropout_edge

from common.lightgnn import RealOps

ORIG = Path(__file__).parent / "original_diffclus"


def load_original():
    """context manager yielding namespace(model, pool, utils, train, hpo); keep all use of the originals inside the block"""
    from common.isolate import isolated_import
    import contextlib

    @contextlib.contextmanager
    def cm():
        with isolated_import(ORIG, []):
            from types import SimpleNamespace
            yield SimpleNamespace(
                model=importlib.import_module("diffclus.model"), pool=importlib.import_module("diffclus.pool"),
                utils=importlib.import_module("diffclus.utils"), train=importlib.import_module("diffclus.train"),
                hpo=importlib.import_module("configs.hpo_best_params").HPO_BEST_PARAMS)
    return cm()


# ---------------------------------------------------------------- weighted model
def _enc(enc, x, ei, ew):
    for conv, bn, act in zip(enc.convs, enc.bns, enc.acts):          # = original Encoder.forward + edge_weight
        x = act(bn(conv(x, ei, ew)))
    return x


def make_model_class(orig):
    DiffClus = orig.model.DiffClus

    class WeightedDiffClus(DiffClus):
        def __init__(self, *a, normalized_weights=False, **k):
            super().__init__(*a, **k)                                # same init RNG draws as the original
            if normalized_weights:                                   # weights are already D^-1/2 (A+I) D^-1/2-like
                for enc in (self.online_encoder, self.target_encoder):
                    for c in enc.convs:
                        c.normalize = False

        @torch.no_grad()
        def embed_real(self, x, ei):
            """embedding of the REAL graph: an ordinary unweighted graph, so GCN normalisation + self loops ALWAYS, even when this model
            was trained on a graph whose weights are already the propagation operator (normalize=False on its convs)."""
            convs = list(self.online_encoder.convs)
            saved = [c.normalize for c in convs]
            for c in convs:
                c.normalize = True
            try:
                return self.embed(x, ei)
            finally:
                for c, v in zip(convs, saved):
                    c.normalize = v

        @torch.no_grad()
        def embed(self, x, ei, ew=None):
            self.eval()
            if isinstance(ei, RealOps):                               # real graph, memory-light (common/lightgnn.py)
                enc = self.online_encoder
                for i, (conv, bn, act) in enumerate(zip(enc.convs, enc.bns, enc.acts)):
                    x = act(bn(ei.gcn(conv, x, base=(i == 0))))
                return x.detach()
            return _enc(self.online_encoder, x, ei, ew).detach()

        def phase1_loss(self, x1, ei1, x2, ei2, ew1=None, ew2=None):
            z1o, z2o = _enc(self.online_encoder, x1, ei1, ew1), _enc(self.online_encoder, x2, ei2, ew2)
            q1, q2 = self.predictor(z1o), self.predictor(z2o)
            with torch.no_grad():
                z1t = _enc(self.target_encoder, x1, ei1, ew1).detach()
                z2t = _enc(self.target_encoder, x2, ei2, ew2).detach()
            q1, q2 = F.normalize(q1, dim=-1), F.normalize(q2, dim=-1)
            z1t, z2t = F.normalize(z1t, dim=-1), F.normalize(z2t, dim=-1)
            return 2 - (q1 * z2t).sum(-1).mean() - (q2 * z1t).sum(-1).mean()

        def phase2_loss(self, x, ei, cand, ew=None):
            h = _enc(self.online_encoder, x, ei, ew)
            with torch.no_grad():
                h_t = _enc(self.target_encoder, x, ei, ew)
                probs_t = self.soft_assignment(h_t)
            pairs = self.dual_gate_pairs(h_t, cand, probs_t)         # original gates, unchanged
            h_n = F.normalize(h, dim=-1)
            topo = (1.0 - (h_n[pairs[0]] * h_n[pairs[1]]).sum(-1)).mean() if pairs.size(1) > 0 else h_n.new_tensor(0.0)
            c_n = F.normalize(self.cluster_centers, dim=-1)
            cc_mask = ~torch.eye(self.n_clusters, dtype=torch.bool, device=h.device)
            div = (c_n @ c_n.T)[cc_mask].mean()
            probs = self.soft_assignment(h)
            s2, d2 = ei
            w = torch.ones(s2.size(0), 1, device=h.device) if ew is None else ew.view(-1, 1).to(h.dtype)
            nbr_sum = torch.zeros_like(probs_t).index_add_(0, d2, probs_t[s2] * w)
            deg = torch.zeros(h.size(0), 1, device=h.device).index_add_(0, d2, w)
            n_mean = (nbr_sum / deg.clamp(min=1)).clamp(min=1e-8)
            n_mean = n_mean / n_mean.sum(-1, keepdim=True)
            smooth = F.mse_loss(probs, n_mean)
            return topo + div + self.neighbor_weight * smooth, dict(
                topo=topo.item(), diversity=div.item(), smooth=smooth.item(), n_pos=int(pairs.size(1)))
    return WeightedDiffClus


# ---------------------------------------------------------------- pool
def _diffusion(x, ei, ew, n, alpha, hops, normalized, orig, dev):
    if ew is None:
        return orig.pool.compute_ppr_diffusion(x, ei, n, alpha, hops, dev)           # original, unit weights
    if normalized:
        T = torch.sparse_coo_tensor(ei, ew, (n, n)).coalesce()
    else:
        sl = torch.arange(n, device=dev)
        r, c = torch.cat([ei[0], sl]), torch.cat([ei[1], sl])
        w = torch.cat([ew, torch.ones(n, device=dev)])
        deg = torch.zeros(n, device=dev).index_add_(0, r, w)
        T = torch.sparse_coo_tensor(torch.stack([r, c]), w / deg.clamp(min=1)[r], (n, n)).coalesce()
    z = x
    with torch.no_grad():
        for _ in range(hops):
            z = (1 - alpha) * torch.sparse.mm(T, z) + alpha * x
    return z


@torch.no_grad()
def build_pool(orig, x, ei, ew, n, dev, hp, kind, normalized, push_top_m=32):
    """candidate pool P = E u KNN(diffused features); kind 'exact' | 'approx'. Returns (pool, info)."""
    k_eff = int(min(hp["knn_k"], n - 1))
    z = _diffusion(x, ei, ew, n, hp["ppr_alpha"], hp["ppr_hops"], normalized, orig, dev)
    if kind == "exact":
        knn = orig.pool.knn_only_edges(z, k_eff, dev)
    else:
        cand = orig.pool.sparse_truncated_reach(ei, n, hp["ppr_alpha"], hp["ppr_hops"], push_top_m, 1e-4, dev)
        knn = orig.pool.restricted_feature_knn(z, cand, k_eff, dev, 4096)
        knn = torch.cat([knn, knn.flip(0)], dim=1)
    pool = torch.unique(torch.cat([ei, knn], dim=1), dim=1)
    return pool, {"pool": kind, "knn_k": int(hp["knn_k"]), "knn_k_effective": k_eff,
                  "knn_k_capped": k_eff < hp["knn_k"], "pool_edges": int(pool.size(1))}


# ---------------------------------------------------------------- training (= original train_diffclus, model kept)


def train_model(orig, WModel, x, ei, ew, cand, n_clusters, seed, hp, epochs_p1, epochs_p2, n_layers, dev,
                normalized=False, kmeans_n_init=10):
    """Same steps / RNG draws as original `train_diffclus`; returns the trained model (and its final embeddings)."""
    orig.utils.set_seed(seed)
    model = WModel(in_dim=x.size(1), hidden_dim=hp["hidden_dim"], n_clusters=n_clusters, n_layers=n_layers,
                   momentum=hp["momentum"], temp=hp["temp"], coassign_floor_mult=hp["coassign_floor_mult"],
                   neighbor_weight=hp["neighbor_weight"], normalized_weights=normalized).to(dev)

    def aug(p_e, p_f):                                               # = original utils.augment, plus the kept-edge weights
        if p_e > 0:
            new_ei, mask = dropout_edge(ei, p=p_e)
        else:
            new_ei, mask = ei, None
        new_ew = None if ew is None else (ew if mask is None else ew[mask])
        if p_f > 0:
            fm = torch.empty(x.size(1), device=dev).uniform_(0, 1) < p_f
            new_x = x.clone()
            new_x[:, fm] = 0.0
        else:
            new_x = x
        return new_x, new_ei, new_ew

    opt1 = torch.optim.Adam(model.trainable_parameters(), lr=hp["lr_p1"], weight_decay=1e-5)
    for _ in range(epochs_p1):
        model.train()
        x1, ei1, ew1 = aug(hp["drop_edge_p_1"], hp["drop_feat_p_1"])
        x2, ei2, ew2 = aug(hp["drop_edge_p_2"], hp["drop_feat_p_2"])
        opt1.zero_grad()
        loss = model.phase1_loss(x1, ei1, x2, ei2, ew1, ew2)
        loss.backward()
        opt1.step()
        model.update_target(hp["momentum"])
    model.eval()
    with torch.no_grad():
        h0 = model.embed(x, ei, ew)
    Z0 = F.normalize(h0, dim=-1).cpu().numpy()
    km = KMeans(n_clusters=n_clusters, n_init=kmeans_n_init, random_state=seed).fit(Z0)
    c = km.cluster_centers_
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
    model.cluster_centers.data = torch.tensor(c, dtype=torch.float32, device=dev)
    opt2 = torch.optim.Adam([
        {"params": model.online_encoder.parameters(), "lr": hp["lr_p2"] * 0.05, "weight_decay": 1e-5},
        {"params": [model.cluster_centers], "lr": hp["lr_p2"], "weight_decay": 0.0}])
    last = {}
    for _ in range(epochs_p2):
        model.train()
        loss2, last = model.phase2_loss(x, ei, cand, ew)
        opt2.zero_grad()
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(model.online_encoder.parameters(), max_norm=0.5)
        opt2.step()
        model.update_target(hp["momentum"])
    model.eval()
    return model, last
