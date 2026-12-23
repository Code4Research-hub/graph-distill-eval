"""GCGP glue: hyperparameter lookup (reads the authors' config.txt files at run time) and graph post-processing."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from .ratios import DONOR, FAMILY, PUBLIC_TRAIN_SIZE, TUNED_TOL, family


def _rows(path: Path):
    return [ln.split() for ln in path.read_text().splitlines() if ln.strip()]


def config_rows(orig: Path):
    """[(dataset_lower, size_nodes, ridge, K, learn_A, norm, epochs|None, source_file)] from the three config.txt files.
    gcgp/config.txt gives a RATIO of the public train set and a kernel; only SGNK rows are used (the kernel we run)."""
    out = []
    for r in _rows(orig / "gcgp_ogb" / "config.txt"):            # name size ridge K learn_A norm epochs
        out.append((r[0].lower(), int(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6]), "gcgp_ogb"))
    for r in _rows(orig / "gcgp_reddit" / "config.txt"):         # name size ridge K learn_A norm
        out.append((r[0].lower(), int(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]), None, "gcgp_reddit"))
    for r in _rows(orig / "gcgp" / "config.txt"):                # name ratio ridge k learn_A kernel
        ds = r[0].lower()
        if r[5] == "SGNK" and ds in PUBLIC_TRAIN_SIZE:
            out.append((ds, round(float(r[1]) * PUBLIC_TRAIN_SIZE[ds]), float(r[2]), int(r[3]), int(r[4]), 0, None, "gcgp"))
    return out


def resolve_hparams(dataset: str, n_syn: int, orig: Path, overrides: dict | None = None):
    """Pick the config row of the same dataset with learn_A=1 closest in size (log scale). "tuned" only if that row exists,
    is learn_A=1 and within TUNED_TOL of n_syn. Datasets with learn_A=1 rows only elsewhere / none borrow the closest row of the
    same dataset (any learn_A) or of the DONOR dataset. The authors tuned learn_A=0 for the small datasets, so those are never
    tuned for the structure-learning variant. Returns (hp, source)."""
    rows = config_rows(orig)
    ds = dataset
    same1 = [r for r in rows if r[0] == ds and r[4] == 1]
    sameany = [r for r in rows if r[0] == ds]
    if same1:
        pool, kind = same1, "own"
    elif sameany:
        pool, kind = sameany, "own_learnA0"
    else:
        donor = DONOR[ds]
        d1 = [r for r in rows if r[0] == donor and r[4] == 1]
        pool, kind = (d1 or [r for r in rows if r[0] == donor]), f"donor:{donor}"
    best = min(pool, key=lambda r: abs(math.log(max(r[1], 1) / max(n_syn, 1))))
    gap = abs(best[1] - n_syn) / max(n_syn, 1)
    tuned = kind == "own" and best[4] == 1 and gap <= TUNED_TOL
    fam = FAMILY[family(ds)]
    hp = dict(ridge=best[2], K=best[3], norm=best[5], epochs=best[6] or fam["epochs"], lr_X=fam["lr_X"], L=fam["L"],
              batch=fam["batch"], accumulate=fam["accumulate"], num_hops=fam["num_hops"], kernel="SGNK", learn_A=1)
    src = {"tuned": bool(tuned), "kind": kind, "row": {"dataset": best[0], "size": best[1], "learn_A": best[4],
                                                       "file": best[7]},
           "size_gap": round(gap, 4)}
    if overrides:
        hp.update(overrides)
        src["overrides"] = sorted(overrides)
        src["tuned"] = False
    return hp, src


def adjacency_to_graph(A: torch.Tensor, symmetrize: bool = False, orientation: str = "method"):
    """GCGP's discretized adjacency (n x n, diagonal forced to 1 by its own discretize) -> edge_index.
    DEFAULT (symmetrize=False): the matrix as the method produced it, directed. ORIENTATION: the method's own propagation is
    GCF(A,X) = D^-1/2 A D^-1/2 X, i.e. node i aggregates from the nodes j with A[i,j]=1, so the message flows j -> i; in PyG
    (flow source_to_target) that is edge_index = [j; i]. `orientation="method"` (default) does this. `orientation="authors_script"` is
    edge_index = A.nonzero().t() = [i; j] as in the authors' link_pred_GCGP.py / generalization.py, which is the TRANSPOSE of what the method
    trained with (measured on Cora 1%: GCN test accuracy 0.17-0.35 with it vs 0.69-0.74 with the method's orientation).
    Self loops dropped (GCN layers add their own). Alpha is unconstrained, so the matrix is
    generally not symmetric; the size accounting then counts directed entries. symmetrize=True: a pair is an edge if either
    direction is (OR), a graph the method did not select (denser). Density before and after OR is recorded either way."""
    n = A.size(0)
    B = A.clone()
    B.fill_diagonal_(0)
    Bb = B > 0
    directed = int(Bb.sum())
    U = Bb | Bb.T
    sym_pairs = int(torch.triu(U, 1).sum())
    both = int(torch.triu(Bb & Bb.T, 1).sum())
    use = U if symmetrize else Bb
    ei = use.nonzero(as_tuple=False).T.contiguous()      # rows i, cols j with A[i,j]=1
    if orientation == "method":
        ei = ei.flip(0).contiguous()                       # message j -> i
    elif orientation != "authors_script":
        raise ValueError(f"orientation must be 'method' or 'authors_script', got {orientation!r}")
    deg = (U.sum(1))
    n_pairs = n * (n - 1) // 2
    stats = dict(directed_edges=directed, directed_density=directed / max(n * (n - 1), 1),
                 undirected_pairs_after_or=sym_pairs, density_after_or=sym_pairs / n_pairs if n_pairs else 0.0,
                 reciprocal_pairs=both, asymmetric_pair_frac=(1 - both / sym_pairs) if sym_pairs else 0.0,
                 isolated_nodes=int((deg == 0).sum()), isolated_frac=float((deg == 0).float().mean()),
                 no_edges=directed == 0, edge_direction="symmetrized (OR)" if symmetrize else f"directed, orientation={orientation}",
                 edges_in_graph=int(ei.size(1)))
    return ei, stats
