"""DisCo glue (not authors' code): stand-ins for the two torch_sparse/MessagePassing pieces the original uses for its max-aggregation, and a CPU
shim for the original's hard-coded `.cuda()` calls. Nothing here changes what the original computes."""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


class SparseAdj:
    """What `LargeScaleCondensing.link_prediction` does with torch_sparse.SparseTensor: build from (row, col, value, sparse_sizes), `.t()`, `.cuda()`."""
    def __init__(self, row, col, value=None, sparse_sizes=None):
        self.row, self.col, self.value, self.sizes = row, col, value, tuple(sparse_sizes)

    def t(self):
        return SparseAdj(self.col, self.row, self.value, (self.sizes[1], self.sizes[0]))

    def cuda(self, *a, **k):
        return self                                  # stays where it is; MaxAggregator moves the indices to x's device

    def to(self, *a, **k):
        return self


class MaxAggregator:
    """`MessagePassing(aggr="max").propagate(adj_t, x=x)`: out[i] = max over edges (i <- j) of x[j]; 0 for nodes without in-edges (PyG's convention).
    SparseTensor `.t()` convention of the original: row = target, col = source. Chunked over edges, so memory is bounded by chunk x d (the
    original materialises E x d messages)."""
    def __init__(self, aggr="max", **_):
        assert aggr == "max"

    def propagate(self, adj, x=None, **_):
        n, d = adj.sizes[0], x.size(1)
        row, col = adj.row.to(x.device), adj.col.to(x.device)
        out = torch.full((n, d), float("-inf"), dtype=x.dtype, device=x.device)
        step = max(1, (1 << 26) // max(d, 1))
        for s in range(0, row.numel(), step):
            r, c = row[s:s + step], col[s:s + step]
            out.scatter_reduce_(0, r[:, None].expand(-1, d), x[c], reduce="amax", include_self=True)
        out[torch.isinf(out) & (out < 0)] = 0.0
        return out


@contextlib.contextmanager
def cpu_cuda_shim(enabled: bool):
    """The authors' scripts call `.cuda()` / `torch.cuda.set_device` unconditionally. With enabled=True (no GPU, or --device cpu) these become no-ops
    for the duration of the run, so the unmodified functions run on the CPU. With a GPU nothing is patched."""
    if not enabled:
        yield
        return
    saved = (torch.Tensor.cuda, nn.Module.cuda, torch.cuda.set_device)
    torch.Tensor.cuda = lambda self, *a, **k: self
    nn.Module.cuda = lambda self, *a, **k: self
    torch.cuda.set_device = lambda *a, **k: None
    try:
        yield
    finally:
        torch.Tensor.cuda, nn.Module.cuda, torch.cuda.set_device = saved


@contextlib.contextmanager
def int64_stays_on_cpu():
    """edge_construction of the original keeps its dense n x n matrix `adj_syn` on the HOST (it would not fit a T4 at larger sizes), then does
    `torch.nonzero(adj_syn).T.cuda()` and indexes `adj_syn[idx[0], idx[1]]` with those indices. Older PyTorch let a CPU tensor be indexed by GPU indices;
    current PyTorch raises "indices should be either on cpu or on the same device as the indexed tensor (cpu)". For the duration of that call only,
    `.cuda()` leaves int64 tensors (the only ones it moves there: the nonzero indices) where they are; floats still go to the GPU. Same values."""
    orig = torch.Tensor.cuda

    def cuda(self, *a, **k):
        return self if self.dtype == torch.int64 else orig(self, *a, **k)

    torch.Tensor.cuda = cuda
    try:
        yield
    finally:
        torch.Tensor.cuda = orig
