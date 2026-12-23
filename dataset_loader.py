"""
Single dataset loader shared by every distillation method.

Supported: cora, citeseer, pubmed, photo, computers, cs, physics, flickr,
           ogbn-arxiv, reddit, ogbn-products

    from dataset_loader import load_dataset
    data = load_dataset("cora")                       # PyG Data
    data = load_dataset("photo", split="random", seed=0)

Returned object is a ``torch_geometric.data.Data`` with
    x, y (long, shape [N]), edge_index (undirected, coalesced, no self loops by default),
    train_mask / val_mask / test_mask (bool, [N]),
    and plain attributes: name, num_classes, split_name, split_seed, meta (dict of stats).

Design rules
  * Raw datasets are never modified on disk; all cleaning happens on the in-memory copy.
  * Every failure is raised as a subclass of ``DatasetError`` with an actionable message.
  * OOM is raised as ``DatasetOOMError`` (never silently swallowed) so callers can log "OOM".
  * One shared split definition (``SplitConfig``) is used for every dataset that
    has no public split; datasets with a public split use it when split="public".
"""
from __future__ import annotations

import builtins
import contextlib
import difflib
import gc
import os
import shutil
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, Optional, Tuple

import torch

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class DatasetError(Exception):
    """Base class for all loader errors."""


class UnknownDatasetError(DatasetError):
    pass


class DatasetDependencyError(DatasetError):
    pass


class DatasetDownloadError(DatasetError):
    pass


class DatasetCorruptError(DatasetError):
    pass


class DatasetDiskError(DatasetError):
    pass


class DatasetOOMError(DatasetError):
    pass


class SplitError(DatasetError):
    pass


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    family: str                 # planetoid | amazon | coauthor | flickr | reddit | ogb
    pyg_name: str               # name passed to the underlying constructor
    has_public_split: bool
    approx_disk_gb: float       # download + processed, used for the disk check only
    approx_ram_gb: float        # rough peak RAM for loading, used for the warning only


_SPECS: Dict[str, DatasetSpec] = {s.name: s for s in [
    DatasetSpec("cora",         "planetoid", "Cora",     True,  0.05, 0.5),
    DatasetSpec("citeseer",     "planetoid", "CiteSeer", True,  0.05, 0.5),
    DatasetSpec("pubmed",       "planetoid", "PubMed",   True,  0.10, 1.0),
    DatasetSpec("photo",        "amazon",    "Photo",     False, 0.10, 1.0),
    DatasetSpec("computers",    "amazon",    "Computers", False, 0.20, 1.5),
    DatasetSpec("cs",           "coauthor",  "CS",        False, 0.30, 2.0),
    DatasetSpec("physics",      "coauthor",  "Physics",   False, 0.80, 4.0),
    DatasetSpec("flickr",       "flickr",    "Flickr",    True,  0.50, 3.0),
    DatasetSpec("ogbn-arxiv",   "ogb",       "ogbn-arxiv",   True, 0.30, 4.0),
    DatasetSpec("reddit",       "reddit",    "Reddit",    True,  3.50, 14.0),
    DatasetSpec("ogbn-products", "ogb",      "ogbn-products", True, 4.00, 18.0),
]}

_ALIASES = {
    "citeseer": "citeseer", "cite-seer": "citeseer",
    "amazon-photo": "photo", "amazon_photo": "photo",
    "amazon-computers": "computers", "amazon_computers": "computers",
    "coauthor-cs": "cs", "coauthor_cs": "cs",
    "coauthor-physics": "physics", "coauthor_physics": "physics",
    "arxiv": "ogbn-arxiv", "ogbn_arxiv": "ogbn-arxiv",
    "products": "ogbn-products", "ogbn_products": "ogbn-products",
}


def available_datasets() -> list[str]:
    return list(_SPECS)


def _resolve_name(name: str) -> DatasetSpec:
    if not isinstance(name, str) or not name.strip():
        raise UnknownDatasetError(f"Dataset name must be a non-empty string, got {name!r}.")
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _SPECS:
        close = difflib.get_close_matches(key, list(_SPECS) + list(_ALIASES), n=3)
        hint = f" Did you mean: {close}?" if close else ""
        raise UnknownDatasetError(
            f"Unknown dataset {name!r}.{hint} Available: {available_datasets()}")
    return _SPECS[key]


# --------------------------------------------------------------------------- #
# Shared split definition (single source of truth for all datasets)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SplitConfig:
    """Used whenever split='random', and for datasets with no public split.

    Stratified by class: for every class, ``train_frac`` / ``val_frac`` of its
    nodes go to train / val, the rest to test. Defaults are PLACEHOLDERS pending
    the user's decision (see README, "Open decisions").
    """
    train_frac: float = 0.10
    val_frac: float = 0.10
    min_per_class: int = 1       # guarantees every class appears in train and val


DEFAULT_SPLIT = SplitConfig()


def make_random_split(y: torch.Tensor, cfg: SplitConfig = DEFAULT_SPLIT,
                      seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (0 < cfg.train_frac < 1 and 0 < cfg.val_frac < 1 and cfg.train_frac + cfg.val_frac < 1):
        raise SplitError(f"Invalid split fractions: {cfg}")
    n = y.numel()
    g = torch.Generator().manual_seed(int(seed))
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    for c in torch.unique(y[y >= 0]).tolist():
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        k = idx.numel()
        n_tr = max(cfg.min_per_class, int(round(k * cfg.train_frac)))
        n_va = max(cfg.min_per_class, int(round(k * cfg.val_frac)))
        if n_tr + n_va >= k:
            raise SplitError(f"Class {c} has only {k} nodes; too few for split {cfg}.")
        train[idx[:n_tr]] = True
        val[idx[n_tr:n_tr + n_va]] = True
    test = ~(train | val)
    test &= (y >= 0)
    return train, val, test


NODE_MODES = ("all", "split", "heldout")
DEFAULT_HELDOUT_FRAC = 0.20     # GUESS, pending the user's choice
DEFAULT_HELDOUT_SEED = 0        # fixed, independent of the method/run seed -> same set for every method


def make_heldout_mask(y: torch.Tensor, frac: float = DEFAULT_HELDOUT_FRAC,
                      seed: int = DEFAULT_HELDOUT_SEED) -> torch.Tensor:
    """Class-stratified seeded held-out set: nodes whose LABELS distillation never sees."""
    if not (0 < frac < 1):
        raise SplitError(f"heldout_frac must be in (0,1), got {frac}")
    g = torch.Generator().manual_seed(int(seed))
    held = torch.zeros(y.numel(), dtype=torch.bool)
    for c in torch.unique(y[y >= 0]).tolist():
        idx = (y == c).nonzero(as_tuple=True)[0]
        k = min(int(round(idx.numel() * frac)), idx.numel() - 1)   # keep >=1 node per class visible
        if k > 0:
            held[idx[torch.randperm(idx.numel(), generator=g)[:k]]] = True
    return held


def index_hash(mask: torch.Tensor) -> str:
    import hashlib
    return hashlib.md5(mask.nonzero(as_tuple=True)[0].numpy().astype("int64").tobytes()).hexdigest()[:12]


def save_node_sets(data, path: str) -> None:
    """Persist what downstream needs to reuse the exact same node sets."""
    obj = {"name": data.name, "node_mode": data.node_mode, "meta": data.meta,
           "distill_idx": data.distill_mask.nonzero(as_tuple=True)[0],
           "heldout_idx": data.heldout_mask.nonzero(as_tuple=True)[0]}
    for k in ("train_mask", "val_mask", "test_mask"):
        if getattr(data, k, None) is not None:
            obj[k.replace("_mask", "_idx")] = getattr(data, k).nonzero(as_tuple=True)[0]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(obj, path)


# --------------------------------------------------------------------------- #
# Environment helpers
# --------------------------------------------------------------------------- #


def default_root() -> str:
    env = os.environ.get("GDE_DATA_ROOT")
    if env:
        return env
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/data"
    return os.path.join(os.getcwd(), "data")


def _free_ram_gb() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def _check_disk(root: str, need_gb: float, already_present: bool) -> None:
    if already_present:
        return
    os.makedirs(root, exist_ok=True)
    free = shutil.disk_usage(root).free / 1024 ** 3
    if free < need_gb:
        raise DatasetDiskError(
            f"Need ~{need_gb:.1f} GB free under {root} but only {free:.1f} GB available. "
            f"Free space (e.g. delete other datasets under {root}) or set GDE_DATA_ROOT "
            f"to a bigger volume.")


@contextlib.contextmanager
def _ogb_compat():
    """Make OGB usable non-interactively on new torch versions. Environment-level only:
    (1) OGB asks input('Will you proceed? (y/N)') before downloading -> answer 'y';
    (2) torch>=2.6 defaults weights_only=True which breaks OGB/PyG processed files."""
    old_input, old_load = builtins.input, torch.load
    builtins.input = lambda *a, **k: "y"

    def _load(*a, **k):
        k.setdefault("weights_only", False)
        return old_load(*a, **k)
    torch.load = _load
    try:
        yield
    finally:
        builtins.input, torch.load = old_input, old_load


@contextlib.contextmanager
def _torch_load_compat():
    old_load = torch.load

    def _load(*a, **k):
        k.setdefault("weights_only", False)
        return old_load(*a, **k)
    torch.load = _load
    try:
        yield
    finally:
        torch.load = old_load


# --------------------------------------------------------------------------- #
# Per-family raw loaders. Each returns (Data, public_masks or None)
# --------------------------------------------------------------------------- #


def _import_pyg():
    try:
        import torch_geometric  # noqa: F401
    except ImportError as e:
        raise DatasetDependencyError(
            "torch_geometric is not installed. On Kaggle: `pip install torch_geometric`.") from e


def _load_planetoid(spec, root):
    from torch_geometric.datasets import Planetoid
    ds = Planetoid(os.path.join(root, "planetoid"), spec.pyg_name)
    d = ds[0]
    return d, (d.train_mask, d.val_mask, d.test_mask)


def _load_amazon(spec, root):
    from torch_geometric.datasets import Amazon
    return Amazon(os.path.join(root, "amazon"), spec.pyg_name)[0], None


def _load_coauthor(spec, root):
    from torch_geometric.datasets import Coauthor
    return Coauthor(os.path.join(root, "coauthor"), spec.pyg_name)[0], None


def _load_flickr(spec, root):
    from torch_geometric.datasets import Flickr
    d = Flickr(os.path.join(root, "flickr"))[0]
    return d, (d.train_mask, d.val_mask, d.test_mask)


# PyG downloads Reddit from data.dgl.ai, which does not resolve from some networks (Kaggle).
# Same reddit.zip (DGL's own bucket) is tried in order.
_REDDIT_URLS = (
    "https://data.dgl.ai/dataset/reddit.zip",
    "https://dgl-data.s3-accelerate.amazonaws.com/dataset/reddit.zip",
    "https://dgl-data.s3.us-west-2.amazonaws.com/dataset/reddit.zip",
)


def _load_reddit(spec, root):
    from torch_geometric.datasets import Reddit
    path = os.path.join(root, "reddit")
    errs = []
    for url in _REDDIT_URLS:
        cls = type("RedditMirror", (Reddit,), {"url": url})
        try:
            d = cls(path)[0]
            return d, (d.train_mask, d.val_mask, d.test_mask)
        except Exception as e:                     # DNS / HTTP / truncated zip -> next mirror
            errs.append(f"{url}: {type(e).__name__}: {e}")
            shutil.rmtree(os.path.join(path, "raw"), ignore_errors=True)
            shutil.rmtree(os.path.join(path, "processed"), ignore_errors=True)
    raise DatasetDownloadError("Reddit download failed on all mirrors:\n  " + "\n  ".join(errs))


def _load_ogb(spec, root):
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError as e:
        raise DatasetDependencyError("`ogb` is not installed. Run `pip install ogb`.") from e
    with _ogb_compat():
        ds = PygNodePropPredDataset(spec.pyg_name, root=os.path.join(root, "ogb"))
        sp = ds.get_idx_split()
    d = ds[0]
    n = d.num_nodes
    masks = []
    for k in ("train", "valid", "test"):
        m = torch.zeros(n, dtype=torch.bool)
        m[sp[k]] = True
        masks.append(m)
    return d, tuple(masks)


_LOADERS: Dict[str, Callable] = {
    "planetoid": _load_planetoid, "amazon": _load_amazon, "coauthor": _load_coauthor,
    "flickr": _load_flickr, "reddit": _load_reddit, "ogb": _load_ogb,
}

# processed-folder name used by each family, to detect an existing cache / purge a corrupt one
def _cache_dir(spec: DatasetSpec, root: str) -> str:
    sub = {"planetoid": os.path.join("planetoid", spec.pyg_name),
           "amazon": os.path.join("amazon", spec.pyg_name),
           "coauthor": os.path.join("coauthor", spec.pyg_name),
           "flickr": "flickr", "reddit": "reddit",
           "ogb": os.path.join("ogb", spec.pyg_name.replace("-", "_"))}[spec.family]
    return os.path.join(root, sub)


# --------------------------------------------------------------------------- #
# Cleaning + validation
# --------------------------------------------------------------------------- #


def _clean(data, spec, *, remove_self_loops: bool, make_undirected: bool):
    from torch_geometric.data import Data
    from torch_geometric.utils import coalesce, remove_self_loops as _rsl, to_undirected

    if getattr(data, "x", None) is None:
        raise DatasetCorruptError(f"{spec.name}: node features missing.")
    if getattr(data, "y", None) is None:
        raise DatasetCorruptError(f"{spec.name}: labels missing.")
    n = data.x.size(0)
    y = data.y.view(-1).long()
    ei = data.edge_index.long()
    if ei.numel() and (ei.min() < 0 or ei.max() >= n):
        raise DatasetCorruptError(f"{spec.name}: edge_index has node ids outside [0,{n}).")
    if make_undirected:
        ei = to_undirected(ei, num_nodes=n)
    if remove_self_loops:
        ei, _ = _rsl(ei)
    ei = coalesce(ei, num_nodes=n)
    x = data.x.float() if data.x.is_floating_point() else data.x.float()
    if not torch.isfinite(x).all():
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)  # reported in meta
        nan_fixed = True
    else:
        nan_fixed = False
    out = Data(x=x, y=y, edge_index=ei, num_nodes=n)
    return out, nan_fixed


def _validate(d, spec):
    n = d.num_nodes
    for k in ("train_mask", "val_mask", "test_mask"):
        m = getattr(d, k)
        if m.dtype != torch.bool or m.numel() != n:
            raise SplitError(f"{spec.name}: {k} malformed.")
    if (d.train_mask & d.val_mask).any() or (d.train_mask & d.test_mask).any() \
            or (d.val_mask & d.test_mask).any():
        raise SplitError(f"{spec.name}: train/val/test masks overlap.")
    if int(d.train_mask.sum()) == 0:
        raise SplitError(f"{spec.name}: empty train set.")


def _meta(d, spec, nan_fixed: bool) -> dict:
    from torch_geometric.utils import degree
    n = d.num_nodes
    deg = degree(d.edge_index[0], n)
    m = {
        "name": spec.name,
        "num_nodes": n,
        "num_edges": int(d.edge_index.size(1) // 2),     # undirected edge count
        "num_directed_edges": int(d.edge_index.size(1)),
        "num_features": int(d.x.size(1)),
        "num_classes": int(d.y.max().item()) + 1,
        "num_isolated": int((deg == 0).sum()),
        "avg_degree": float(deg.mean()),
        "feature_nan_fixed": nan_fixed,
        "num_unlabeled": int((d.y < 0).sum()),
    }
    if getattr(d, "train_mask", None) is not None:
        m.update(num_train=int(d.train_mask.sum()), num_val=int(d.val_mask.sum()),
                 num_test=int(d.test_mask.sum()), label_rate=float(d.train_mask.sum()) / n)
    return m


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def load_dataset(name: str,
                 root: Optional[str] = None,
                 node_mode: str = "heldout",
                 heldout_frac: float = DEFAULT_HELDOUT_FRAC,
                 heldout_seed: int = DEFAULT_HELDOUT_SEED,
                 split: str = "none",
                 seed: int = 0,
                 split_config: SplitConfig = DEFAULT_SPLIT,
                 remove_self_loops: bool = True,
                 make_undirected: bool = True,
                 retries: int = 3,
                 verbose: bool = True,
                 lp_remove_edges: bool = False,
                 lp_val_frac: float = 0.05,
                 lp_test_frac: float = 0.10,
                 lp_edge_seed: int = 0):
    """Load one dataset as a clean PyG Data object.

    node_mode decides which nodes' LABELS distillation may use (graph structure and features of
    all nodes stay visible, i.e. transductive):
      'heldout' (DEFAULT) a fixed, class-stratified, seeded set (heldout_frac, heldout_seed) is never
                          used by distillation; downstream evaluates on it
      'all'               every node and label
      'split'             original public train split (shared random split if none): distillation sees
                          train labels only; val+test are the held-out nodes
    Result carries distill_mask / heldout_mask (+ meta); the held-out set does not depend on the method
    or run seed.

    lp_remove_edges: link-prediction setting. The shared edge split (common/edges.py, one per dataset, seeded by
    lp_edge_seed, independent of the method and run seed) is drawn from the full graph and the validation + test
    edges are REMOVED from data.edge_index before anything sees it (full edge list kept in data.edge_index_full,
    split in data.edge_split). Default False: the graph is untouched and link-prediction results on graphs distilled
    from it are flagged leaky (held-out edges influenced the distillation).

    split: 'public'  -> official split (error if the dataset has none)
           'random'  -> SplitConfig stratified random split with ``seed``
           'auto'    -> public if the dataset has one, else random
           'none'    -> (DEFAULT) no masks at all: distillation uses every node and label.
                        Splits are only needed for downstream tasks; ask for them there.
    """
    spec = _resolve_name(name)
    root = root or default_root()
    if node_mode not in NODE_MODES:
        raise SplitError(f"node_mode must be one of {NODE_MODES}, got {node_mode!r}.")
    if node_mode == "split" and split == "none":
        split = "auto"
    if split not in ("none", "auto", "public", "random"):
        raise SplitError(f"split must be 'none', 'auto', 'public' or 'random', got {split!r}.")
    if split == "public" and not spec.has_public_split:
        raise SplitError(f"{spec.name} has no public split; use split='random' or 'auto'.")
    eff_split = ("public" if spec.has_public_split else "random") if split == "auto" else split
    # split == "none": no masks are attached (see below)

    _import_pyg()
    cache = _cache_dir(spec, root)
    present = os.path.isdir(cache) and any(True for _ in os.scandir(cache))
    _check_disk(root, spec.approx_disk_gb, present)
    ram = _free_ram_gb()
    if verbose and ram is not None and ram < spec.approx_ram_gb:
        print(f"[dataset_loader] warning: ~{spec.approx_ram_gb:.0f} GB RAM expected for "
              f"{spec.name}, only {ram:.1f} GB available; may OOM.")

    loader = _LOADERS[spec.family]
    raw, public_masks, last_err = None, None, None
    t0 = time.time()
    attempt = 0
    while attempt < max(1, retries):
        attempt += 1
        try:
            with _torch_load_compat():
                raw, public_masks = loader(spec, root)
            break
        except DatasetError:
            raise
        except (MemoryError, torch.cuda.OutOfMemoryError) as e:
            raise DatasetOOMError(f"OOM while loading {spec.name}: {e}") from e
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise DatasetOOMError(f"OOM while loading {spec.name}: {e}") from e
            last_err = e
        except OSError as e:
            if getattr(e, "errno", None) == 28:     # ENOSPC
                raise DatasetDiskError(f"Disk full while loading {spec.name}: {e}") from e
            last_err = e
        except Exception as e:   # network errors, truncated archives, pickle errors...
            last_err = e
        # failure: a half-downloaded / corrupt cache is the usual cause -> purge once
        if verbose:
            print(f"[dataset_loader] {spec.name} attempt {attempt}/{retries} failed: "
                  f"{type(last_err).__name__}: {last_err}")
        # a half-downloaded file (e.g. Google Drive returning an HTML page for Flickr, which shows
        # up as "allow_pickle=False") is purged on EVERY failed attempt; only our own cache dir
        if os.path.isdir(cache):
            shutil.rmtree(cache, ignore_errors=True)
        gc.collect()
        time.sleep(min(2 ** attempt, 10))
    if raw is None:
        raise DatasetDownloadError(
            f"Could not load {spec.name} after {retries} attempts "
            f"(last error: {type(last_err).__name__}: {last_err}). Check internet access "
            f"(Kaggle: enable Internet in notebook settings), disk space, and library versions.")

    try:
        data, nan_fixed = _clean(raw, spec, remove_self_loops=remove_self_loops,
                                 make_undirected=make_undirected)
        del raw
        if eff_split == "none":
            pass
        elif eff_split == "public":
            if public_masks is None:
                raise SplitError(f"{spec.name}: public masks unavailable.")
            data.train_mask, data.val_mask, data.test_mask = [m.bool() for m in public_masks]
        else:
            data.train_mask, data.val_mask, data.test_mask = make_random_split(
                data.y, split_config, seed)
        if eff_split != "none":
            _validate(data, spec)
        labeled = data.y >= 0
        if node_mode == "all":
            data.heldout_mask = torch.zeros_like(labeled)
            data.distill_mask = labeled.clone()
        elif node_mode == "split":
            data.distill_mask = data.train_mask & labeled
            data.heldout_mask = data.val_mask | data.test_mask
        else:
            data.heldout_mask = make_heldout_mask(data.y, heldout_frac, heldout_seed) & labeled
            data.distill_mask = labeled & ~data.heldout_mask
        data.node_mode = node_mode
        data.name = spec.name
        data.num_classes = int(data.y.max().item()) + 1
        data.split_name = eff_split
        data.split_seed = int(seed) if eff_split == "random" else None
        data.meta = _meta(data, spec, nan_fixed)
        from common.size import graph_size
        data.meta["size"] = graph_size(data.x, data.edge_index, y=data.y,
                                       undirected_simple=bool(remove_self_loops and make_undirected))
        data.meta["split"] = eff_split
        data.meta.update(node_mode=node_mode, num_distill=int(data.distill_mask.sum()),
                         num_heldout=int(data.heldout_mask.sum()),
                         heldout_frac=heldout_frac if node_mode == "heldout" else None,
                         heldout_seed=heldout_seed if node_mode == "heldout" else None,
                         heldout_hash=index_hash(data.heldout_mask),
                         distill_hash=index_hash(data.distill_mask))
        data.meta["split_config"] = asdict(split_config) if eff_split == "random" else None
        data.meta["lp_edges_removed"] = False
        if lp_remove_edges:
            from common.edges import make_edge_split, train_graph_edges
            sp = make_edge_split(data.edge_index, data.num_nodes, lp_val_frac, lp_test_frac, lp_edge_seed)
            data.edge_index_full, data.edge_split = data.edge_index, sp
            data.edge_index = train_graph_edges(sp)
            data.meta.update(lp_edges_removed=True, edge_split_hash=sp["hash"], lp_val_frac=lp_val_frac,
                             lp_test_frac=lp_test_frac, lp_edge_seed=int(lp_edge_seed),
                             num_edges_after_removal=int(data.edge_index.size(1) // 2))
        data.meta["load_seconds"] = round(time.time() - t0, 2)
    except (MemoryError, torch.cuda.OutOfMemoryError) as e:
        raise DatasetOOMError(f"OOM while preprocessing {spec.name}: {e}") from e
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise DatasetOOMError(f"OOM while preprocessing {spec.name}: {e}") from e
        raise
    if verbose:
        m = data.meta
        print(f"[dataset_loader] {spec.name}: N={m['num_nodes']:,} E={m['num_edges']:,} "
              f"F={m['num_features']} C={m['num_classes']} mode={node_mode} "
              f"distill/heldout={m['num_distill']}/{m['num_heldout']} split={eff_split}"
              + (f" train/val/test={m['num_train']}/{m['num_val']}/{m['num_test']}"
                 if eff_split != "none" else ""))
    return data


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=available_datasets())
    p.add_argument("--root", default=None)
    p.add_argument("--split", default="none")
    a = p.parse_args()
    for nm in a.names:
        try:
            load_dataset(nm, root=a.root, split=a.split)
        except DatasetError as e:
            print(f"[FAIL] {nm}: {type(e).__name__}: {e}")
