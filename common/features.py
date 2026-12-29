"""Feature normalization shared by distillation adapters and downstream evaluation.

A distilled graph lives in the feature space its method trained in (e.g. GDEM works on row-normalized
or standardized features). Downstream evaluation must feed the REAL graph through the identical
transform, so the transform is stored with the distilled graph (`feat_norm`) and re-applied here.
"""
from __future__ import annotations

import torch

STANDARDIZE = {"flickr", "reddit", "ogbn-arxiv", "ogbn-products"}   # GraphSAINT-style, as in GDEM/Bonsai


def default_mode(name: str) -> str:
    return "standard" if name in STANDARDIZE else "row"


def fit_feature_norm(x: torch.Tensor, mode: str, fit_mask: torch.Tensor | None = None) -> dict:
    """mode: 'row' (PyG NormalizeFeatures) | 'standard' (StandardScaler fit on fit_mask rows) | 'row_standard' (row, then standard) | 'none'."""
    if mode in ("row", "none"):
        return {"mode": mode}
    if mode == "row_standard":                   # DisCo/GCond-style: PyG NormalizeFeatures first, then StandardScaler fit on fit_mask rows
        from sklearn.preprocessing import StandardScaler
        xr = _apply_base(x, {"mode": "row"})
        xf = xr if fit_mask is None else xr[fit_mask]
        sc = StandardScaler().fit(xf.numpy())
        return {"mode": "row_standard", "mean": torch.tensor(sc.mean_, dtype=torch.float),
                "scale": torch.tensor(sc.scale_, dtype=torch.float)}
    if mode == "standard":
        from sklearn.preprocessing import StandardScaler
        xf = x if fit_mask is None else x[fit_mask]
        sc = StandardScaler().fit(xf.numpy())
        return {"mode": "standard", "mean": torch.tensor(sc.mean_, dtype=torch.float),
                "scale": torch.tensor(sc.scale_, dtype=torch.float)}
    raise ValueError(f"unknown feature normalization {mode!r}")


def apply_feature_norm(x: torch.Tensor, info: dict, edge_index: torch.Tensor | None = None) -> torch.Tensor:
    """info may carry `gcf_hops` K (GCGP distils features that live AFTER K graph-convolution hops of the standardized
    features): then `edge_index` (the real graph the evaluation is allowed to use, e.g. TRAIN edges only for link
    prediction) is required and x <- GCF^K(base transform of x)."""
    out = _apply_base(x, info)
    cols = info.get("cols")                      # methods that select feature columns (Bonsai's decision-tree selection)
    hops = int(info.get("gcf_hops", 0) or 0)
    if hops:
        if edge_index is None:
            raise ValueError(f"feature transform needs the graph ({hops} GCF hops): pass edge_index")
        from common.edges import gcf
        out = gcf(out, edge_index, hops)
    if cols is not None:
        out = out[:, torch.as_tensor(cols, dtype=torch.long)]
    return out


def _apply_base(x: torch.Tensor, info: dict) -> torch.Tensor:
    mode = info["mode"]
    if mode == "none":
        return x.clone()
    if mode == "row":
        x = x - x.min()
        return x / x.sum(dim=-1, keepdim=True).clamp(min=1.0)
    if mode == "standard":
        return (x - info["mean"]) / info["scale"]
    if mode == "row_standard":
        return (_apply_base(x, {"mode": "row"}) - info["mean"]) / info["scale"]
    raise ValueError(f"unknown feature normalization {mode!r}")
