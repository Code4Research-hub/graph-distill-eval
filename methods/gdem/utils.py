"""GDEM glue: our PyG Data -> the structures the original code expects, hyperparameter lookup."""
from __future__ import annotations

import contextlib
import json
import os
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..base import MethodConfigError
from .ratios import (DONOR, FULL_EIGH_MAX_N, INIT_SELECTION_FRAC, ORIGINAL_TRUNCATED,
                      PUBLIC_TRAIN_SIZE, STANDARDIZE_FEATURES, TRUNC_K, TUNED_NATIVE, TUNED_TOL)


def prepare_features(data, mode: str = "auto") -> torch.Tensor:
    """Reproduce the original feature preprocessing on top of OUR raw features.
    'row'      : torch_geometric NormalizeFeatures (what get_dataset() does for Planetoid)
    'standard' : StandardScaler fit on the distillation (labeled) nodes, as DataGraphSAINT does on train rows
    'none'     : leave as is"""
    if mode == "auto":
        mode = "standard" if data.name in STANDARDIZE_FEATURES else "row"
    if mode == "none":
        return data.x.clone()
    if mode == "row":
        from torch_geometric.data import Data
        from torch_geometric.transforms import NormalizeFeatures
        return NormalizeFeatures()(Data(x=data.x.clone())).x
    if mode == "standard":
        from sklearn.preprocessing import StandardScaler
        x = data.x.numpy()
        sc = StandardScaler().fit(x[data.distill_mask.numpy()])
        return torch.FloatTensor(sc.transform(x))
    raise ValueError(f"unknown feature normalization {mode!r}")


def to_gdem_input(data, transd2ind_cls, feature_norm: str = "auto", seed: int = 0):
    """Build the original `Transd2Ind` object from our loader's Data (no original code edited).
    train := data.distill_mask (nodes whose labels distillation may use; the held-out set never
    appears in any index set). Graph structure/features of all nodes stay visible (transductive, as in
    the original, whose Laplacian spectrum is of the full graph). val/test index sets are only needed
    because Transd2Ind wants them: feat_init's MLP uses `val` to pick its best epoch, so val = test =
    the public val set in 'split' mode, otherwise a seeded random INIT_SELECTION_FRAC subset of the
    distillation nodes (small to avoid 3 full-size adjacency copies)."""
    n = data.num_nodes
    train = data.distill_mask
    if data.node_mode == "split":
        sel = data.val_mask.clone()
    else:
        g = torch.Generator().manual_seed(int(seed))
        pool = train.nonzero(as_tuple=True)[0]
        sub = pool[torch.randperm(pool.numel(), generator=g)[:max(1, int(pool.numel() * INIT_SELECTION_FRAC))]]
        sel = torch.zeros(n, dtype=torch.bool)
        sel[sub] = True
    shim = SimpleNamespace(
        num_nodes=n, edge_index=data.edge_index, x=prepare_features(data, feature_norm),
        y=data.y, train_mask=train, val_mask=sel, test_mask=sel, num_classes=data.num_classes)
    return transd2ind_cls(shim)


class FastIndexList(list):
    """list whose .index() is O(1). The original get_train_lcc calls idx_lcc.index(i) for every train
    node, which is quadratic and intractable when train = all nodes; same result, no code edited."""
    def __init__(self, it):
        super().__init__(it)
        self._pos = {v: i for i, v in enumerate(self)}

    def index(self, v, *a):
        return self._pos[v]


def _load_cfg(path: Path):
    if not path.is_file():
        raise MethodConfigError(f"config file not found: {path} (copy the original config/ folder "
                                f"into methods/gdem/original/config/)")
    return json.loads(path.read_text())


def resolve_hparams(dataset, n_syn, override, cfg_dir: Path, donor=None):
    """Returns (hparams, source). Priority: user override > tuned config > borrowed config.
    Ratio is now a fraction of ALL nodes, so configs are matched by synthetic size n_syn (the original
    keys are fractions of the public train set; n_syn_c = int(rate * PUBLIC_TRAIN_SIZE)). A config is
    'tuned' only if it belongs to this dataset and its n_syn is within TUNED_TOL of ours."""
    import math
    if override and "distill" in override:
        return dict(override["distill"]), {"tuned": False, "source": "user"}
    cfg = _load_cfg(cfg_dir / "config_distill.json")
    own = dataset in TUNED_NATIVE
    src_ds = dataset if own else (donor or DONOR.get(dataset))
    if src_ds not in TUNED_NATIVE:
        raise MethodConfigError(f"No tuned configs for {dataset!r} and no valid donor ({src_ds!r}); "
                                f"pass kwargs donor=<one of {sorted(TUNED_NATIVE)}> or hparams.")
    cands = []
    for rate in TUNED_NATIVE[src_ds]:
        key = f"{src_ds}-{rate}"
        if key in cfg:
            cands.append((int(rate * PUBLIC_TRAIN_SIZE[src_ds]), key))
    if not cands:
        raise MethodConfigError(f"config_distill.json has no entries for {src_ds!r}")
    n_c, key = min(cands, key=lambda c: abs(math.log(max(n_syn, 1)) - math.log(c[0])))
    hp = dict(cfg[key])
    tuned = own and abs(n_syn - n_c) <= TUNED_TOL * n_c
    hp["eigen_k"] = n_syn                        # every tuned config has eigen_k == n_syn
    return hp, {"tuned": tuned, "source": key if tuned else f"borrowed:{key}", "config_n_syn": n_c}


def resolve_init_hparams(dataset, override, cfg_dir: Path, donor=None):
    if override and "init" in override:
        return dict(override["init"]), {"tuned": False, "source": "user"}
    cfg = _load_cfg(cfg_dir / "config_init.json")
    if dataset in cfg:
        return dict(cfg[dataset]), {"tuned": True, "source": dataset}
    donor = donor or DONOR.get(dataset)
    if donor not in cfg:
        raise MethodConfigError(f"no feat-init config for {dataset!r} and donor {donor!r} unavailable "
                                f"(config_init.json has {sorted(cfg)}).")
    return dict(cfg[donor]), {"tuned": False, "source": f"borrowed:{donor}"}


def make_args(hp: dict, dataset: str, ratio: float, seed: int, init: bool = False) -> Namespace:
    """Namespace mirroring what distill.py / feat_init.py build from argparse + config."""
    base = dict(dataset=dataset, reduction_rate=float(ratio), seed=seed, expID=seed,
                normalize_features=True, hidden_dim=256, nlayers=2, epoch_gnn=2000,
                evaluate_gnn=None, runs=1)
    base.update(hp)
    # configs carry their own `reduction_rate` (original train-fraction); ours must win
    base.update(dataset=dataset, reduction_rate=float(ratio), seed=seed, expID=seed)
    return Namespace(**base)


@contextlib.contextmanager
def in_dir(path):
    """The original code writes ./data, ./initial_feat, ./saved_ours relative to cwd."""
    os.makedirs(path, exist_ok=True)
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _truncated_eigen(L, d: Path, k=TRUNC_K):
    """Same procedure/files as original get_eigh for large graphs: eigsh SA + LA, k each."""
    from scipy.sparse.linalg import eigsh
    f = {n: d / n for n in ("eigenvalues.npy", "eigenvectors.npy",
                            "eigenvalues_la.npy", "eigenvectors_la.npy")}
    if not all(p.exists() for p in f.values()):
        v1, e1 = eigsh(A=L, k=k, which="SA", tol=1e-5)
        v2, e2 = eigsh(A=L, k=k, which="LA", tol=1e-5)
        for n, arr in zip(f, (v1, e1, v2, e2)):
            np.save(f[n], arr)
    v = np.hstack([np.load(f["eigenvalues.npy"]), np.load(f["eigenvalues_la.npy"])])
    e = np.hstack([np.load(f["eigenvectors.npy"]), np.load(f["eigenvectors_la.npy"])])
    idx = np.argsort(v)
    return v[idx], e[:, idx]


def lcc_and_eigen(ds, ut, gd, name, max_full_n=FULL_EIGH_MAX_N):
    """== preprocess.py. LCC + spectrum are graph-only, cached under ./data/<name>/ (original file
    names). idx_lcc is cached too: eigenvectors are only valid for the node order they were computed
    with. Spectrum: full eigh if LCC <= max_full_n, else truncated (K=1000 smallest + 1000 largest);
    names in the original's own truncated list always use the original code path.
    Returns idx_lcc, evals, evecs, info."""
    import scipy.sparse as sp
    d = Path("data") / name
    f_lcc = d / "idx_lcc.npy"
    cached = f_lcc.exists() and (d / "eigenvalues.npy").exists()
    if cached:
        idx_lcc = FastIndexList(np.load(f_lcc).tolist())
        L = None
    else:
        idx_lcc, adj_norm_lcc, _ = ds.get_largest_cc(gd.adj_full, gd.num_nodes, name)
        d.mkdir(parents=True, exist_ok=True)
        np.save(f_lcc, idx_lcc)
        L = sp.eye(len(idx_lcc)) - adj_norm_lcc
    idx_lcc = FastIndexList(idx_lcc)
    n_lcc = len(idx_lcc)
    truncated = name in ORIGINAL_TRUNCATED or n_lcc > max_full_n
    if name in ORIGINAL_TRUNCATED or not truncated:
        if L is not None:
            ds.get_eigh(L, name, True)            # original code path (full or its own eigsh)
        evals, evecs = ds.load_eigen(name)
    else:
        if L is None and not (d / "eigenvalues_la.npy").exists():
            raise MethodConfigError(f"cache in {d} is a full spectrum but truncated is required; "
                                    f"delete {d} and rerun.")
        evals, evecs = _truncated_eigen(L, d)
    info = {"lcc_nodes": n_lcc, "spectrum": f"truncated(K={TRUNC_K}+{TRUNC_K})" if truncated else "full"}
    return idx_lcc, torch.FloatTensor(evals), torch.FloatTensor(evecs), info
