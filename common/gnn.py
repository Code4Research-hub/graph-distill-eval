"""Shared GNN for every method whose distillation loop trains/uses a GNN.

Why: the GNN inside the distillation loop should be identical across methods so differences
are not caused by the architecture. A method that needs a GNN must obtain it ONLY through
``build_gnn()``. Where the original code hard-wires its own GNN, the adapter injects this one
(e.g. by rebinding the name in the original module's namespace at runtime, never by editing
the file) and records ``gnn_policy`` in the output metadata; if injection is impossible the
adapter records ``gnn_policy: "original"`` so the deviation is visible in the results.

Spec below is a PLACEHOLDER (matches GDEM/GCond defaults: 2-layer GCN, 256 hidden).
Adjacency accepted: dense Tensor [n,n] or torch sparse; it is used AS IS (pass an already
normalized adjacency), use ``normalize_adj`` for raw ones.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GNNSpec:
    arch: str = "gcn"
    hidden_dim: int = 256
    nlayers: int = 2
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4


SHARED_GNN_SPEC = GNNSpec()


def normalize_adj(adj: torch.Tensor, self_loops: bool = True) -> torch.Tensor:
    """D^-1/2 (A+I) D^-1/2 for a dense adjacency."""
    if self_loops:
        adj = adj + torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
    d = adj.sum(1).clamp(min=1e-12).pow(-0.5)
    return d[:, None] * adj * d[None, :]


class GCN(nn.Module):
    def __init__(self, in_dim, n_classes, spec: GNNSpec = SHARED_GNN_SPEC):
        super().__init__()
        dims = [in_dim] + [spec.hidden_dim] * (spec.nlayers - 1) + [n_classes]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = spec.dropout
        self.spec = spec

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, self.training)
        for i, lin in enumerate(self.lins):
            x = adj @ lin(x) if not adj.is_sparse else torch.sparse.mm(adj, lin(x))
            if i < len(self.lins) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return F.log_softmax(x, dim=1)


def build_gnn(in_dim: int, n_classes: int, spec: GNNSpec = SHARED_GNN_SPEC) -> nn.Module:
    if spec.arch != "gcn":
        raise NotImplementedError(f"shared GNN arch {spec.arch!r} not implemented")
    return GCN(in_dim, n_classes, spec)


def gnn_spec_dict(spec: GNNSpec = SHARED_GNN_SPEC) -> dict:
    return asdict(spec)
