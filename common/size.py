"""Size accounting applied IDENTICALLY to every graph (real or distilled, any method).

Storage convention (state it next to every reported number):
  features : dense float32, n * d * 4 bytes.   (also reported: CSR float32+int32 `feature_bytes_sparse`, because real
             bag-of-words features are sparse and synthetic ones are dense)
  edges    : counted as UNDIRECTED stored pairs (u<=v, a self loop counts once), each pair = 2 x int32 indices = 8 bytes,
             plus one float32 weight = 4 bytes if the graph is weighted (any weight != 1). A graph whose edge set or weights are
             not symmetric (e.g. GCGP's directed adjacency) is counted as directed entries (flag `edge_symmetric=False`).
  nodes    : no bytes of their own (ids are implicit); they enter through features and edge indices.
  total_bytes = feature_bytes + edge_bytes          <- the budget axis
  labels   : OUTSIDE the total, reported in `label_bytes`: hard = n * 4 (int32), soft = n * C * 4 (float32).
Ratios to the real graph (same convention): node_ratio, edge_ratio, byte_ratio.
"""
from __future__ import annotations

import torch

FLOAT_B, INDEX_B = 4, 4


def _undirected_count(edge_index: torch.Tensor, n: int) -> int:
    if edge_index.numel() == 0:
        return 0
    s, d = edge_index
    u, v = torch.minimum(s, d).long(), torch.maximum(s, d).long()
    return int(torch.unique(u * n + v).numel())


def _symmetric(edge_index, edge_weight, n) -> bool:
    A = torch.sparse_coo_tensor(edge_index, edge_weight.double(), (n, n)).coalesce()
    D = (A - A.t()).coalesce()
    return bool(D.values().abs().max() < 1e-6) if D.values().numel() else True


def graph_size(x: torch.Tensor, edge_index: torch.Tensor, edge_weight=None, y=None, y_soft=None,
               undirected_simple: bool = False) -> dict:
    """undirected_simple=True: edge_index holds both directions and no self loops/duplicates (the loader's real graph),
    so the undirected count is E/2 without a unique pass."""
    n, d = x.shape
    weighted = edge_weight is not None and not bool(torch.allclose(edge_weight.float(), torch.ones_like(edge_weight.float())))
    symmetric = True
    if weighted:
        symmetric = _symmetric(edge_index, edge_weight, n)
    elif not undirected_simple:
        symmetric = _symmetric(edge_index, torch.ones(edge_index.size(1)), n) if edge_index.numel() else True
    if not symmetric:
        n_edges = int(edge_index.size(1))
    elif undirected_simple:
        n_edges = int(edge_index.size(1) // 2)
    else:
        n_edges = _undirected_count(edge_index, n)
    edge_bytes = n_edges * (2 * INDEX_B + (FLOAT_B if weighted else 0))
    feature_bytes = n * d * FLOAT_B
    nnz = int((x != 0).sum())
    out = {"num_nodes": int(n), "num_features": int(d), "num_edges": n_edges, "weighted": weighted,
           "edge_symmetric": symmetric, "feature_bytes": feature_bytes, "edge_bytes": edge_bytes,
           "total_bytes": feature_bytes + edge_bytes,
           "feature_bytes_sparse": nnz * (FLOAT_B + INDEX_B) + (n + 1) * INDEX_B,
           "feature_nnz": nnz}
    if y_soft is not None:
        out["label_bytes"], out["labels"] = int(y_soft.numel()) * FLOAT_B, "soft"
    elif y is not None:
        out["label_bytes"], out["labels"] = int(n) * INDEX_B, "hard"
    return out


def size_ratios(syn: dict, real: dict) -> dict:
    return {"node_ratio": syn["num_nodes"] / real["num_nodes"],
            "edge_ratio": syn["num_edges"] / max(real["num_edges"], 1),
            "byte_ratio": syn["total_bytes"] / real["total_bytes"],
            "byte_ratio_feature_sparse_real": syn["total_bytes"] / (real["feature_bytes_sparse"] + real["edge_bytes"])}
