"""Stand-ins for what GCond's ORIGINAL code needs from packages that are gone or not installable here (the original files stay untouched):

* `torch_sparse`  (only SparseTensor construction / .t() / .to() / matmul are used): minimal SparseTensor + matmul, used ONLY if the real package is absent.
* `torch_geometric.data.NeighborSampler`  (removed from PyG 2.x; GCond samples the neighbourhoods of a class' training nodes with it): `NeighborSampler`
  below reproduces the old class for the one way GCond calls it: SparseTensor adjacency, `sizes`, `.sample(batch) -> (batch_size, n_id, adjs)` with
  `adjs` outermost layer first, each `(SparseTensor [targets x sources], None, (n_sources, n_targets))`. Per target node, `size` neighbours are drawn
  uniformly WITHOUT replacement (all of them if it has fewer), entries keep the adjacency values (no re-scaling), `n_id` = targets first then the newly
  reached nodes (torch_sparse's sample_adj; the order of the new nodes is sorted here, appearance order there - a relabelling only).
"""
from __future__ import annotations

import contextlib
import sys
import types

import torch

_CSR_CACHE = {}


class Adj(tuple):
    """PyG's `Adj(adj_t, e_id, size)` namedtuple: `.to(device)` moves the sparse matrix (GCond calls it on every sampled layer)."""
    def __new__(cls, adj_t, e_id, size):
        return super().__new__(cls, (adj_t, e_id, size))

    def to(self, *a, **k):
        return Adj(self[0].to(*a, **k), self[1], self[2])


class SparseTensor:
    def __init__(self, row=None, col=None, value=None, sparse_sizes=None, **_):
        self.row_, self.col_, self.value_, self.sizes_ = row, col, value, tuple(int(s) for s in sparse_sizes)
        self._mat = None

    def t(self):
        return SparseTensor(self.col_, self.row_, self.value_, (self.sizes_[1], self.sizes_[0]))

    def coo(self):
        return self.row_, self.col_, self.value_

    def to(self, *a, **k):
        d = a[0] if a else k.get("device")
        return SparseTensor(self.row_.to(d), self.col_.to(d), None if self.value_ is None else self.value_.to(d), self.sizes_)

    def cuda(self, *a, **k):
        return self.to("cuda")

    def cpu(self):
        return self.to("cpu")

    def size(self, dim):
        return self.sizes_[dim]

    def sparse_sizes(self):
        return self.sizes_

    def mat(self):
        if self._mat is None:
            v = self.value_ if self.value_ is not None else torch.ones(self.row_.numel(), device=self.row_.device)
            self._mat = torch.sparse_coo_tensor(torch.stack([self.row_, self.col_]), v, self.sizes_).coalesce()
        return self._mat


def matmul(src, other, reduce="sum"):
    assert reduce == "sum"
    return torch.sparse.mm(src.mat(), other)


def make_module():
    m = types.ModuleType("torch_sparse")
    m.SparseTensor, m.matmul = SparseTensor, matmul
    return m


def _csr(adj_t_rows, adj_t_cols, adj_t_vals, n):
    """CSR of the matrix with the given rows/cols/values (rows = targets)."""
    order = torch.argsort(adj_t_rows * n + adj_t_cols)
    r, c, v = adj_t_rows[order], adj_t_cols[order], adj_t_vals[order]
    ptr = torch.zeros(n + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(torch.bincount(r, minlength=n), 0)
    return ptr, c, v


class NeighborSampler:
    def __init__(self, edge_index, sizes, node_idx=None, num_nodes=None, return_e_id=True, **kwargs):
        import torch_sparse
        self.SparseTensor = torch_sparse.SparseTensor
        key = id(edge_index)
        if key not in _CSR_CACHE:                           # the 41 per-class samplers of Reddit share one host copy of the adjacency
            row, col, val = edge_index.t().coo()            # PyG: adj_t = edge_index.t(); rows of adj_t are the nodes whose neighbours are drawn
            n = edge_index.sparse_sizes()[0] if hasattr(edge_index, "sparse_sizes") else edge_index.size(0)
            row, col = row.cpu().long(), col.cpu().long()
            val = torch.ones(row.numel()) if val is None else val.cpu().float()
            _CSR_CACHE.clear()
            _CSR_CACHE[key] = (_csr(row, col, val, int(n)), int(n), edge_index)     # keeps edge_index alive so the id stays unique
        self.ptr_col_val, self.n = _CSR_CACHE[key][0], _CSR_CACHE[key][1]
        self.sizes = list(sizes)

    def _sample_layer(self, subset, k):
        ptr, col, val = self.ptr_col_val
        start, deg = ptr[subset], ptr[subset + 1] - ptr[subset]
        m = int(deg.sum())
        local_row = torch.repeat_interleave(torch.arange(subset.numel()), deg)
        offs = torch.arange(m) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
        idx = start[local_row] + offs
        if k >= 0 and bool((deg > k).any()):                # random subset of k per row: sort by (row + U[0,1)), keep the first k of each row
            key = local_row.double() + torch.rand(m, dtype=torch.double)
            perm = torch.argsort(key)
            # after sorting, the entries of row r occupy the same slots as before (rows are in order), so the rank inside the run is `offs`
            sel = offs < k
            idx, local_row = idx[perm][sel], local_row[perm][sel]
        c, v = col[idx], val[idx]
        pos = torch.full((self.n,), -1, dtype=torch.long)
        pos[subset] = torch.arange(subset.numel())
        new = torch.unique(c[pos[c] < 0])
        pos[new] = subset.numel() + torch.arange(new.numel())
        n_id = torch.cat([subset, new])
        return self.SparseTensor(row=local_row, col=pos[c], value=v, sparse_sizes=(subset.numel(), n_id.numel())), n_id

    def sample(self, batch):
        batch = torch.as_tensor(batch, dtype=torch.long)
        n_id, adjs = batch, []
        for k in self.sizes:
            adj_t, n_id = self._sample_layer(n_id, k)
            adjs.append(Adj(adj_t, None, (adj_t.sparse_sizes()[1], adj_t.sparse_sizes()[0])))
        return (batch.numel(), n_id, adjs[::-1]) if len(adjs) > 1 else (batch.numel(), n_id, adjs[0])


@contextlib.contextmanager
def gcond_environment():
    """torch_sparse (if missing) and torch_geometric.data.NeighborSampler for the duration of the block."""
    import torch_geometric.data as pgd
    added_ts = False
    try:
        import torch_sparse  # noqa: F401
    except ImportError:
        sys.modules["torch_sparse"] = make_module()
        added_ts = True
    old = getattr(pgd, "NeighborSampler", None)
    pgd.NeighborSampler = NeighborSampler
    try:
        yield
    finally:
        if old is None:
            delattr(pgd, "NeighborSampler")
        else:
            pgd.NeighborSampler = old
        if added_ts:
            sys.modules.pop("torch_sparse", None)
        _CSR_CACHE.clear()
