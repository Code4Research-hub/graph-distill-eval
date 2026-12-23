"""Link-prediction edge split, shared by every method (one split per dataset, seeded, independent of the run seed),
and the propagation filter used for feature spaces that live after K graph-convolution hops.

Split (what the authors' scripts do with PyG's train_test_split_edges, here made reproducible and sparse):
  * undirected pairs u<v of the REAL graph (no self loops): val 5 %, test 10 %, the rest is train;
  * val / test negatives = as many uniformly sampled node pairs that are NOT an edge of the full graph (so a negative is
    never a true edge), disjoint between val and test.
The split depends only on (dataset edges, fractions, edge_seed); it is hashed (`edge_split_hash`) and stored.
"""
from __future__ import annotations

import hashlib

import torch

DEFAULT_VAL_FRAC, DEFAULT_TEST_FRAC, DEFAULT_EDGE_SEED = 0.05, 0.10, 0


def _pairs(edge_index, n):
    u, v = edge_index
    m = u < v
    code = torch.unique(u[m].long() * n + v[m].long())          # undirected pairs, deduplicated, sorted
    return code


def _sample_negatives(k, n, forbidden_sorted, gen):
    """k distinct pairs u<v (as codes) that are not in `forbidden_sorted` (sorted 1-D code tensor)."""
    out = torch.empty(0, dtype=torch.long)
    max_pairs = n * (n - 1) // 2 - forbidden_sorted.numel()
    if k > max_pairs:
        raise ValueError(f"only {max_pairs} non-edges exist, {k} negatives requested")
    while out.numel() < k:
        need = int((k - out.numel()) * 1.3) + 16
        u = torch.randint(0, n, (need,), generator=gen)
        v = torch.randint(0, n, (need,), generator=gen)
        a, b = torch.minimum(u, v), torch.maximum(u, v)
        ok = a != b
        code = torch.unique(a[ok] * n + b[ok])
        code = code[~torch.isin(code, forbidden_sorted)]
        code = code[~torch.isin(code, out)]
        out = torch.cat([out, code[torch.randperm(code.numel(), generator=gen)]])
    return out[:k]


def _to_ei(code, n):
    return torch.stack([code // n, code % n])


def split_hash(sp) -> str:
    h = hashlib.md5()
    for k in ("train_pos", "val_pos", "val_neg", "test_pos", "test_neg"):
        h.update(sp[k].numpy().astype("int64").tobytes())
    return h.hexdigest()[:12]


def make_edge_split(edge_index: torch.Tensor, num_nodes: int, val_frac=DEFAULT_VAL_FRAC, test_frac=DEFAULT_TEST_FRAC,
                    seed=DEFAULT_EDGE_SEED) -> dict:
    """returns dict of [2, m] tensors with u<v: train_pos, val_pos, val_neg, test_pos, test_neg (+ hash, fractions, seed)"""
    n = int(num_nodes)
    allp = _pairs(edge_index.cpu(), n)
    gen = torch.Generator().manual_seed(int(seed))
    perm = allp[torch.randperm(allp.numel(), generator=gen)]
    nv, nt = int(val_frac * perm.numel()), int(test_frac * perm.numel())
    val, test, train = perm[:nv], perm[nv:nv + nt], perm[nv + nt:]
    neg = _sample_negatives(nv + nt, n, allp, gen)
    sp = {"train_pos": _to_ei(train.sort().values, n), "val_pos": _to_ei(val.sort().values, n),
          "test_pos": _to_ei(test.sort().values, n),
          "val_neg": _to_ei(neg[:nv], n), "test_neg": _to_ei(neg[nv:], n)}
    sp.update(val_frac=val_frac, test_frac=test_frac, edge_seed=int(seed), num_nodes=n)
    sp["hash"] = split_hash(sp)
    return sp


def undirected(ei_upper: torch.Tensor) -> torch.Tensor:
    """[2,m] pairs -> both directions"""
    return torch.cat([ei_upper, ei_upper.flip(0)], dim=1)


def train_graph_edges(sp) -> torch.Tensor:
    """message-passing / supervision graph of the REAL graph = TRAIN edges only (both directions)"""
    return undirected(sp["train_pos"])


def gcf(x: torch.Tensor, edge_index: torch.Tensor, hops: int) -> torch.Tensor:
    """x <- (D^-1/2 (A+I) D^-1/2)^hops x, sparse. Same operator as OgbNodeDataLoader.GCF / LoadData.GCF
    (adjacency with self loops, symmetric normalisation, `hops` times)."""
    n = x.size(0)
    sl = torch.arange(n, device=x.device)
    r = torch.cat([edge_index[0].to(x.device), sl])
    c = torch.cat([edge_index[1].to(x.device), sl])
    A = torch.sparse_coo_tensor(torch.stack([r, c]), torch.ones(r.numel(), device=x.device), (n, n)).coalesce()
    deg = torch.sparse.sum(A, 1).to_dense()
    d = deg.pow(-0.5)
    i, j = A.indices()
    F = torch.sparse_coo_tensor(A.indices(), A.values() * d[i] * d[j], (n, n)).coalesce()
    for _ in range(hops):
        x = torch.sparse.mm(F, x)
    return x
