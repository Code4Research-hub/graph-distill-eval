"""GNN-free, label-free graph score (task 4, optional): S1 / S2 of the GW-CCA evaluator (original_gwcca/, definition NOT modified).

Scores a saved distilled graph (A_s, X_s) against the real graph (A, X). No labels, no GNN. For every score the same graph's references
are reported beside it, because raw S2 is not comparable across datasets or sizes:
  scrambled_edges    same nodes/features, edge entries randomly permuted (same density and weight multiset)
  shuffled_features  same edges, feature rows permuted
  no_edges           0 by definition
  random_induced     the induced subgraph of n random real nodes (n = number of synthetic nodes)
  coarsening         n KMeans clusters of the real graph (smoothed features), cluster-mean features, aggregated edges
Faithfulness rules (flagged, never silently changed):
  * Feature space: the REAL features are put through the transform stored with the distilled graph (`feat_norm`: standardisation or
    row normalisation, optional K-hop propagation), exactly like the NC task; the dimension must match.
  * Direction: the score aggregates row i over entries A[i, j] > 0. A distilled graph stores messages src->dst, so A[dst, src] = w
    (GCGP's own propagation). Directed graphs are scored natively AND as max(A, A^T) (`symmetrised_max`); both are reported.
  * Weights: the score row-normalises A, so only non-negative weights are meaningful. A graph with negative off-diagonal weights is NOT scored as
    given (status of that variant: NEGATIVE_WEIGHTS); a separately labelled `clipped_at_0` variant (negatives set to 0) is scored instead.
    The diagonal is ignored by the score (self-loops removed on purpose in its definition).
  * Size: graphs with fewer than `min_nodes` (27) synthetic nodes are flagged `small_graph_unreliable` (the tests found 13 nodes unreliable).
"""
from __future__ import annotations

import importlib.util
import os
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import torch

from common.features import apply_feature_norm, default_mode, fit_feature_norm
from ..base import EvalError, check_same_node_sets, is_oom, oom_result, register

_ORIG = os.path.join(os.path.dirname(__file__), "original_gwcca")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_gwcca_{name}", os.path.join(_ORIG, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@dataclass
class GwccaConfig:
    k: int = 32
    ds: Sequence[int] = (4, 8)
    n_ref_seeds: int = 5
    min_nodes: int = 27
    coarsening: bool = True
    max_kmeans_cells: float = 2e9      # N_real * n_syn above this: coarsening reference skipped (reported)
    ref_seed: int = 100
    allow_leaky: bool = True
    device: str = "cpu"                # unused; the score is CPU/numpy


def _is_directed(M, tol=1e-5):
    """Asymmetric beyond float round-off (GDEM's dense I - U diag(l) U^T is symmetric only up to ~1e-8)."""
    D = (M - M.T)
    if D.nnz == 0:
        return False
    return bool(np.abs(D.data).max() > tol * max(np.abs(M.data).max(), 1e-300))


def candidate_adjacency(g):
    """(A, stats). A[dst, src] = w (1 if the graph has no weights), duplicates summed, n x n csr."""
    n = int(g.x.size(0))
    ei = g.edge_index.cpu().numpy()
    w = getattr(g, "edge_weight", None)
    w = np.ones(ei.shape[1]) if w is None else w.detach().cpu().numpy().astype(np.float64)
    A = sp.coo_matrix((w, (ei[1], ei[0])), shape=(n, n)).tocsr()
    off = A - sp.diags(A.diagonal())
    off.eliminate_zeros()
    coo = off.tocoo()
    neg = coo.data < 0
    stats = {"off_diagonal_entries": int(coo.nnz), "negative_entries": int(neg.sum()),
             "negative_fraction": float(neg.mean()) if coo.nnz else 0.0,
             "min_weight": float(coo.data.min()) if coo.nnz else 0.0, "max_weight": float(coo.data.max()) if coo.nnz else 0.0,
             "isolated_nodes": int(((abs(off) + abs(off.T)).sum(1).A1 == 0).sum()),
             "directed": _is_directed(off), "density": float(coo.nnz / max(n * (n - 1), 1)),
             "weights_all_equal": bool(coo.nnz == 0 or np.allclose(coo.data, coo.data[0])),
             "edge_weight_is_normalized": bool(getattr(g, "edge_weight_is_normalized", False))}
    return A, off, stats


def _scramble(rng, off, directed):
    """Permute off-diagonal entries over all off-diagonal positions (same count/weight multiset). Symmetric graphs keep symmetry."""
    n = off.shape[0]
    if directed:
        r, c = np.where(~np.eye(n, dtype=bool))
        vals = off[r, c].A1 if sp.issparse(off) else off[r, c]
        R = np.zeros((n, n)); R[r, c] = rng.permutation(vals)
        return sp.csr_matrix(R)
    iu = np.triu_indices(n, 1)
    D = off.toarray(); R = np.zeros((n, n)); R[iu] = rng.permutation(D[iu])
    return sp.csr_matrix(R + R.T)


def _score(ev, A, Z, ds):
    return {d: dict(zip(("S1", "S2"), map(float, ev.scores_projected(sp.csr_matrix(A), Z, d)))) for d in ds}


def _agg(runs, ds):
    out = {}
    for d in ds:
        out[d] = {}
        for m in ("S1", "S2"):
            v = np.array([r[d][m] for r in runs])
            out[d][m + "_mean"], out[d][m + "_std"] = float(v.mean()), float(v.std())
    return out


@register("gwcca")
class Gwcca:
    name = "gwcca"
    _ev_cache: dict = {}

    def run_full(self, real, cfg=GwccaConfig()):
        return {"task": "gwcca", "dataset": real.name, "status": "NOT_APPLICABLE",
                "note": "the score compares a distilled graph with the real graph; the real graph scores 1 against itself"}

    def _real_side(self, distilled, real, cfg):
        info = getattr(distilled, "feat_norm", None)
        src = "distilled.feat_norm"
        if not info:
            info, src = fit_feature_norm(real.x, default_mode(real.name), real.distill_mask), "default_mode (graph carried no feat_norm)"
        want = int(info["cols"].numel()) if info.get("cols") is not None else real.x.size(1)   # Bonsai keeps a column subset
        if distilled.x.size(1) != want:
            raise EvalError(f"feature dimension {distilled.x.size(1)} != real {want}: not in the real feature space")
        key = (id(real), cfg.k, src, info.get("mode"), info.get("gcf_hops", 0),
               float(torch.as_tensor(info.get("mean", 0.0)).float().sum()) if info.get("mode") == "standard" else 0.0)
        if key not in self._ev_cache:
            gw = _load("gwcca")
            Xr = apply_feature_norm(real.x, info, real.edge_index).float().cpu().numpy()
            Ar = sp.coo_matrix((np.ones(real.edge_index.size(1)), (real.edge_index[1].numpy(), real.edge_index[0].numpy())),
                               shape=(real.num_nodes,) * 2).tocsr()
            Ar.data[:] = 1.0
            self._ev_cache.clear()
            self._ev_cache[key] = (gw.Evaluator(Ar, Xr, cfg.k), Ar, info, src)
        return self._ev_cache[key]

    def run_distilled(self, distilled, real, cfg: GwccaConfig = GwccaConfig(), **_):
        check_same_node_sets(distilled, real)
        meta = getattr(distilled, "meta", {})
        n = int(distilled.x.size(0))
        base = {"task": "gwcca", "dataset": real.name, "method": meta.get("method"), "ratio": meta.get("ratio"),
                "seed": meta.get("seed"), "node_mode": real.node_mode, "n_syn": n, "k": cfg.k, "ds": list(cfg.ds),
                "small_graph_unreliable": n < cfg.min_nodes, "min_nodes": cfg.min_nodes,
                "lp_edges_removed": bool(real.meta.get("lp_edges_removed", False))}
        t0 = time.time()
        try:
            ev, Ar, info, src = self._real_side(distilled, real, cfg)
            dam = _load("damage")
            Zc = ev.project(distilled.x.float().cpu().numpy())
            A, off, st = candidate_adjacency(distilled)
            res = {**base, "status": "ok", "feat_norm_source": src, "feat_space": {"mode": info["mode"], "gcf_hops": int(info.get("gcf_hops", 0))},
                   "graph": st, "real_gap": {d: ev.gap(d) for d in cfg.ds}, "notes": []}
            if base["small_graph_unreliable"]:
                res["notes"].append(f"n_syn={n} < {cfg.min_nodes}: scores unreliable in the evaluator's own tests; do not rank on them")
            if st["isolated_nodes"] > n / 2:
                res["notes"].append(f"{st['isolated_nodes']} of {n} synthetic nodes have no edge (nnz off-diagonal {st['off_diagonal_entries']}): "
                                    f"the score rests on very few edges; read it against the references")
            variants = {}
            if st["negative_entries"] == 0:
                variants["native"] = off
            else:
                res["notes"].append(f"{st['negative_entries']} negative off-diagonal weights ({st['negative_fraction']:.1%} of entries, min "
                                    f"{st['min_weight']:.3g}): NOT scored as given (the score row-normalises A); scored with negatives set to 0 "
                                    f"as 'clipped_at_0', a different graph")
                variants["clipped_at_0"] = off.maximum(0)
            if st["directed"]:
                base_v = variants.get("native", variants.get("clipped_at_0"))
                variants["symmetrised_max"] = base_v.maximum(base_v.T)
                res["notes"].append("directed edge set: scored as stored (rows = receiving node) and as max(A, A^T)")
            # variant-independent references
            gen = np.random.default_rng(cfg.ref_seed)
            rnd_runs, coarse_runs, skipped = [], [], None
            Ereal = None
            for s in range(cfg.n_ref_seeds):
                rng = np.random.default_rng(cfg.ref_seed + s)
                idx = rng.choice(real.num_nodes, n, replace=False)
                rnd_runs.append(_score(ev, Ar[idx][:, idx], ev.Z[idx], cfg.ds))
                if cfg.coarsening:
                    if real.num_nodes * n > cfg.max_kmeans_cells:
                        skipped = f"coarsening skipped: N*n_syn = {real.num_nodes * n:.2e} > {cfg.max_kmeans_cells:.0e}"
                        continue
                    from sklearn.cluster import KMeans
                    if Ereal is None:
                        Ereal = dam.smooth_embed(ev, Ar, ev.Z)
                    lab = KMeans(n, n_init=1, random_state=s).fit_predict(Ereal)
                    Ac, Zcl = dam.coarsen(lab, n, Ar, ev.Z)
                    coarse_runs.append(_score(ev, Ac, Zcl, cfg.ds))
            common = {"random_induced": _agg(rnd_runs, cfg.ds)}
            if coarse_runs:
                common["coarsening"] = _agg(coarse_runs, cfg.ds)
            if skipped:
                res["notes"].append(skipped)
            res["variants"] = {}
            for vn, Av in variants.items():
                directed_v = _is_directed(Av)
                sc = _score(ev, Av, Zc, cfg.ds)
                scr, shf = [], []
                for s in range(cfg.n_ref_seeds):
                    rng = np.random.default_rng(cfg.ref_seed + 1000 + s)
                    scr.append(_score(ev, _scramble(rng, Av, directed_v), Zc, cfg.ds))
                    shf.append(_score(ev, Av, Zc[rng.permutation(n)], cfg.ds))
                refs = {"scrambled_edges": _agg(scr, cfg.ds), "shuffled_features": _agg(shf, cfg.ds), **common,
                        "no_edges": {d: {"S1_mean": 0.0, "S2_mean": 0.0} for d in cfg.ds}}
                beats = {d: {m: {r: bool(sc[d][m] > refs[r][d][m + "_mean"]) for r in refs} for m in ("S1", "S2")} for d in cfg.ds}
                res["variants"][vn] = {"scores": sc, "references": refs, "beats_reference_mean": beats}
            res["primary_variant"] = "native" if "native" in variants else "clipped_at_0"
            res["seconds"] = time.time() - t0
            return res
        except Exception as e:
            if is_oom(e):
                return oom_result(base, e)
            raise
