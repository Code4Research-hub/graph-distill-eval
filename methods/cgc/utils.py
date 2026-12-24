"""CGC glue: hyperparameter lookup through the authors' own hyperpara() and graph statistics."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from .ratios import AUTHOR_NAME, N_ALL, NATIVE, NATIVE_N_SYN, TUNED_TOL

KEYS = ("adj_T", "alpha", "tau", "aug_ratio")        # the condensation hyper-parameters (the rest of hyperpara() is GCN training)


def defaults(m_para):
    """Parser defaults of the authors' para() (read from the original, not copied)."""
    import sys
    argv, sys.argv = sys.argv, ["x"]
    try:
        a = m_para.para()
    finally:
        sys.argv = argv
    return {k: getattr(a, k) for k in KEYS}


def resolve_hparams(dataset: str, n_syn: int, m_para, overrides: dict | None = None):
    """(hp, source). The authors' hyperpara() has rows only at exact native ratios of cora/citeseer/arxiv/flickr/reddit; for any other
    ratio it silently keeps the parser defaults. We instead take the row of the same dataset whose native node count is closest
    (log scale) to n_syn -- flagged `borrowed` unless within TUNED_TOL --, and the parser defaults for datasets with no row
    (pubmed, photo, computers, cs, physics, products), flagged."""
    ds = AUTHOR_NAME.get(dataset, dataset)
    base = defaults(m_para)
    if ds in NATIVE:
        nat = min(NATIVE_N_SYN[ds], key=lambda r: abs(math.log(max(n_syn, 1) / max(NATIVE_N_SYN[ds][r], 1))))
        a = SimpleNamespace(dataset_name=ds, ratio=nat, **base, epoch=0, dropout=0.0, lr=0.0, weight_decay=0.0)
        a = m_para.hyperpara(a)
        hp = {k: getattr(a, k) for k in KEYS}
        near = NATIVE_N_SYN[ds][nat]
        src = {"source": f"hyperpara({ds}, ratio={nat})", "native_n_syn": near, "n_syn": n_syn,
               "tuned": abs(n_syn - near) <= TUNED_TOL * n_syn, "borrowed": abs(n_syn - near) > TUNED_TOL * n_syn}
    else:
        hp = dict(base)
        src = {"source": "parser defaults of para() (no hyperpara() row for this dataset)", "tuned": False, "borrowed": True,
               "n_syn": n_syn}
    if overrides:
        hp.update({k: overrides[k] for k in overrides if k in KEYS})
        src["overridden"] = sorted(k for k in overrides if k in KEYS)
        src["tuned"] = False
    return hp, src


def graph_stats(a: torch.Tensor, h: torch.Tensor):
    n = a.size(0)
    deg = a.sum(1)
    return {"nodes": int(n), "undirected_edges": int(a.sum().item() // 2), "density": float(a.sum().item() / max(n * (n - 1), 1)),
            "isolated_nodes": int((deg == 0).sum()), "mean_degree": float(deg.mean()),
            "zero_embedding_rows": int((h.abs().sum(1) == 0).sum()), "symmetric": bool(torch.equal(a, a.t()))}
