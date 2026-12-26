"""DeepCGC glue: hyperparameter lookup from the authors' own yaml files / argparse defaults, and graph statistics."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from .ratios import AUTHOR_NAME, NATIVE, NATIVE_N_SYN, TUNED_TOL

# condensation hyper-parameters (the other yaml entries -- epoch, lr, weight_decay, dropout, test_acc -- belong to the GCN evaluation)
KEYS = ("adj_T", "alpha", "epsilon", "ot_epochs", "update_iter", "warmup", "temperature", "delta", "noise_level",
        "weight_decay_ot", "lr_ot", "sigma")


def parser_defaults(main_defs) -> dict:
    """argparse defaults of the authors' main.py (the namespace made by exec-ing the part of main.py before `args = parser.parse_args()`)."""
    a = main_defs["parser"].parse_args([])
    return {k: getattr(a, k) for k in KEYS}


def yaml_rows(config_dir: Path, ds: str):
    """{native ratio: hyper-parameters of generate_adj=1} read from the authors' yaml (never copied)."""
    f = Path(config_dir) / f"{ds}.yaml"
    if not f.exists():
        return {}
    cfg = yaml.safe_load(f.read_text())[ds]
    rows = {}
    for k, v in cfg.items():                               # keys look like 'ratio:0.013'
        rows[float(k.split(":")[1])] = {kk: v["generate_adj:1"][kk] for kk in KEYS}
    return rows


def resolve_hparams(dataset: str, n_syn: int, config_dir, defaults: dict, overrides: dict | None = None):
    """(hp, source). The authors' load_hyperparams raises for any ratio not in the yaml. We take the row of the same dataset whose native node
    count is closest (log scale) to n_syn -- `tuned` only within TUNED_TOL, else `borrowed` --, and the argparse defaults of main.py for datasets
    without a yaml (pubmed, photo, computers, cs, physics, ogbn-products), flagged `borrowed`, never tuned."""
    ds = AUTHOR_NAME.get(dataset, dataset)
    rows = yaml_rows(config_dir, ds) if ds in NATIVE else {}
    if rows:
        nat = min(NATIVE_N_SYN[ds], key=lambda r: abs(math.log(max(n_syn, 1) / max(NATIVE_N_SYN[ds][r], 1))))
        hp = dict(rows[nat])
        near = NATIVE_N_SYN[ds][nat]
        src = {"source": f"config/{ds}.yaml ratio:{nat} generate_adj:1", "native_ratio_row": nat, "native_n_syn": near, "n_syn": n_syn,
               "tuned": abs(n_syn - near) <= TUNED_TOL * n_syn, "borrowed": abs(n_syn - near) > TUNED_TOL * n_syn}
    else:
        hp = dict(defaults)
        src = {"source": "argparse defaults of main.py (no yaml for this dataset)", "tuned": False, "borrowed": True, "n_syn": n_syn}
    if overrides:
        hp.update({k: overrides[k] for k in overrides if k in KEYS})
        src["overridden"] = sorted(k for k in overrides if k in KEYS)
        src["tuned"] = False
    return hp, src


def graph_stats(a: torch.Tensor, h: torch.Tensor):
    """a: the authors' adjacency incl. its diagonal (get_adj keeps self-similarity 1 > T, so every node has a self-loop)."""
    n = a.size(0)
    off = a - torch.diag(torch.diag(a))
    deg = off.sum(1)
    return {"nodes": int(n), "undirected_edges": int(off.sum().item() // 2), "self_loops_in_original_output": int(torch.diag(a).sum()),
            "density": float(off.sum().item() / max(n * (n - 1), 1)), "isolated_nodes": int((deg == 0).sum()), "mean_degree": float(deg.mean()),
            "zero_embedding_rows": int((h.abs().sum(1) == 0).sum()), "symmetric": bool(torch.equal(a, a.t()))}
