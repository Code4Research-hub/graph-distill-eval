"""Memory-light INFERENCE of the project's GNNs on a big real graph (no grad, no per-edge feature vectors).

PyG's message passing builds one vector per edge before summing (Reddit: 2 x 57.3M edges x 1024 hidden x 4 B = 438 GiB). The
same sums can be written as ONE sparse-matrix product, or, for GAT with a single head, as a sparse product whose values are the
attention coefficients (scalars per edge). The maths is identical (GCN / GIN / GAT forward of the SAME trained weights, up to float
summation order); only training on the distilled graph, which is tiny, still uses PyG layers.

  GCN (PyG GCNConv, normalize=True, self loops):  A_hat (x W) + b,  A_hat = D^-1/2 (A+I) D^-1/2 (existing self loops dropped, one added)
  GIN (PyG GINConv, eps buffer):                  nn((1+eps) x + A x);  for nn = Linear the product is moved after the matrix
                                                  (1+eps) x W + A (x W) + b so the sparse product runs on the narrower side
  GAT (PyG GATConv, heads=1, add_self_loops):     softmax-weighted neighbour sum with scalar coefficients, + self term, + bias
The operator A x of the (fixed) input features is computed once and cached. `RealOps.verify` compares every supported layer with the
PyG forward on a small induced subgraph (called once per model type by the tasks).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightInferenceError(RuntimeError):
    pass


class RealOps:
    """Sparse operators of ONE (unweighted) graph. Build once, reuse for every model/seed."""

    def __init__(self, edge_index: torch.Tensor, n: int, device):
        self.n, self.dev = int(n), torch.device(device)
        ei = edge_index.detach().cpu()
        keep = ei[0] != ei[1]
        loops = torch.bincount(ei[0][~keep], minlength=self.n)    # self-loop edges per node: GINConv keeps them, GCN/GAT re-add one
        src, dst = ei[0][keep], ei[1][keep]                       # message src -> dst (PyG source_to_target)
        order = torch.sort(dst, stable=True)[1]
        src, dst = src[order], dst[order]
        deg = torch.bincount(dst, minlength=self.n)               # in-degree without self loop
        crow = torch.zeros(self.n + 1, dtype=torch.long)
        crow[1:] = torch.cumsum(deg, 0)
        dinv = (deg.float() + 1.0).pow(-0.5)
        self.src, self.dst, self.crow = src.to(self.dev), dst.to(self.dev), crow.to(self.dev)
        self.dinv = dinv.to(self.dev)
        self.self_w = (dinv * dinv).to(self.dev)[:, None]           # diagonal of A_hat
        self.loop_cnt = loops.float().to(self.dev)[:, None]
        self.nnz = int(src.numel())
        self._w_norm = (dinv[dst] * dinv[src]).to(self.dev)
        self._ones = None
        self._cache = {}

    # ---- sparse products ---------------------------------------------------------
    def _csr(self, values):
        return torch.sparse_csr_tensor(self.crow, self.src, values, size=(self.n, self.n))

    def _spmm(self, values, h):
        return torch.sparse.mm(self._csr(values), h)

    def agg_norm(self, h):                                          # A_hat h
        return self._spmm(self._w_norm, h) + self.self_w * h

    def agg_sum(self, h):                                           # A h as PyG GINConv sums it (self-loop edges included)
        if self._ones is None:
            self._ones = torch.ones(self.nnz, device=self.dev)
        return self._spmm(self._ones, h) + self.loop_cnt * h

    def _cached(self, key, x, fn):
        hit = self._cache.get(key)
        if hit is not None and hit[0] is x:
            return hit[1]
        out = fn(x)
        self._cache[key] = (x, out)
        return out

    def clear(self):
        self._cache.clear()

    # ---- layers --------------------------------------------------------------------
    @torch.no_grad()
    def gcn(self, conv, x, base=False):
        """GCNConv on this graph (normalize=True semantics). base=True: x is the fixed input matrix (A_hat x is cached)."""
        out_dim, in_dim = conv.lin.weight.shape
        if in_dim <= out_dim:
            ax = self._cached(("gcn",), x, self.agg_norm) if base else self.agg_norm(x)
            out = conv.lin(ax)
        else:
            out = self.agg_norm(conv.lin(x))
        return out if conv.bias is None else out + conv.bias

    @torch.no_grad()
    def gin(self, conv, x, base=False):
        c = 1.0 + (conv.eps.item() if torch.is_tensor(conv.eps) else float(conv.eps))
        lin = conv.nn if isinstance(conv.nn, nn.Linear) else None
        if lin is not None and lin.out_features < lin.in_features:
            hw = F.linear(x, lin.weight)
            out = c * hw + self.agg_sum(hw)
            return out if lin.bias is None else out + lin.bias
        ax = self._cached(("gin",), x, self.agg_sum) if base else self.agg_sum(x)
        return conv.nn(c * x + ax)

    @torch.no_grad()
    def gat(self, conv, x):
        if conv.heads != 1 or getattr(conv, "res", None) is not None or conv.edge_dim is not None or conv.lin is None:
            raise LightInferenceError("light GAT inference supports GATConv with heads=1, no residual/edge features")
        h = conv.lin(x)                                              # [n, C]
        a_s = (h * conv.att_src.view(1, -1)).sum(-1)
        a_d = (h * conv.att_dst.view(1, -1)).sum(-1)
        e = F.leaky_relu(a_s[self.src] + a_d[self.dst], conv.negative_slope)
        e_self = F.leaky_relu(a_s + a_d, conv.negative_slope)
        m = e_self.clone().scatter_reduce_(0, self.dst, e, "amax", include_self=True)
        p = torch.exp(e - m[self.dst])
        p_self = torch.exp(e_self - m)
        den = p_self.clone().index_add_(0, self.dst, p)
        out = self._spmm(p / den[self.dst], h) + (p_self / den)[:, None] * h
        return out if conv.bias is None else out + conv.bias

    # ---- self check ------------------------------------------------------------------
    @staticmethod
    def verify(fn_light, fn_pyg, x, edge_index, n, device, k=400, atol=1e-4):
        """Run both on the subgraph induced by the first k nodes; raises LightInferenceError if they differ."""
        from torch_geometric.utils import subgraph
        k = min(k, n)
        idx = torch.arange(k)
        ei, _ = subgraph(idx.to(edge_index.device), edge_index, num_nodes=n, relabel_nodes=True)
        ei = ei.cpu()
        sub = RealOps(ei, k, device)
        xs = x[:k].to(device)
        with torch.no_grad():
            a = fn_light(sub, xs)
            b = fn_pyg(xs, ei.to(device))
        err = float((a - b).abs().max())
        if not torch.allclose(a, b, atol=atol, rtol=1e-3):
            raise LightInferenceError(f"light inference differs from the PyG forward (max abs diff {err:.2e}); "
                                      f"PyG version change? pass light_inference=False to use the PyG path")
        return err


_OPS = {}


def get_ops(edge_index, n, device):
    """One RealOps per (graph tensor, device); the previous one is dropped when a different graph is asked for."""
    key = (id(edge_index), int(n), str(device))
    if key not in _OPS:
        _OPS.clear()
        _OPS[key] = (edge_index, RealOps(edge_index, n, device))      # keeps edge_index alive so the id stays valid
    return _OPS[key][1]
