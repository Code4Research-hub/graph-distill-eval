"""Helpers to run ORIGINAL method code untouched.

Original repos use flat top-level imports (`from utils import *`, `from dataset import ...`,
`from model.gcn import GCN`) that collide between methods. ``isolated_import`` puts the
original folder on sys.path, hides any same-named modules already loaded, imports what you
ask for, and restores everything on exit. Keep all calls into the original code INSIDE the
with-block (some originals import lazily).
"""
from __future__ import annotations

import contextlib
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace


class _Stub(types.ModuleType):
    """Placeholder for a third-party module that the original imports at module level but that the code
    path we use never calls (e.g. dgl / libKMCUDA / wandb for the non-DGL, non-CUDA-kmeans paths).
    Any use raises ImportError, so a wrongly-routed call fails loudly instead of silently."""
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        sub = sys.modules.get(f"{self.__name__}.{name}")
        if sub is not None:
            return sub
        modname = self.__name__

        class _Unavailable:
            def __init__(self, *a, **k):
                raise ImportError(f"{modname}.{name} is a stub: the real package is not installed")
        _Unavailable.__name__ = name
        return _Unavailable


@contextlib.contextmanager
def _stubbed(names, attr_stubs):
    added, patched = [], []
    for n in names:
        try:
            importlib.import_module(n)
        except ImportError:
            for part in [".".join(n.split(".")[:i]) for i in range(1, n.count(".") + 2)]:
                if part not in sys.modules:
                    sys.modules[part] = _Stub(part)
                    added.append(part)
    for modname, attrs in (attr_stubs or {}).items():
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        for a in attrs:
            if not hasattr(mod, a):
                setattr(mod, a, type(a, (), {"__init__": lambda self, *x, **k: (_ for _ in ()).throw(
                    ImportError(f"{modname}.{a} is a stub"))}))
                patched.append((mod, a))
    try:
        yield
    finally:
        for mod, a in patched:
            delattr(mod, a)
        for n in added:
            sys.modules.pop(n, None)


@contextlib.contextmanager
def isolated_import(folder, names, stubs=(), attr_stubs=None):
    """stubs: module names to stub if NOT installed; attr_stubs: {module: [attr, ...]} added if missing."""
    with _stubbed(stubs, attr_stubs):
        with _isolated(folder, names) as ns:
            yield ns


@contextlib.contextmanager
def _isolated(folder, names):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"original code folder missing: {folder}")
    top = {p.stem for p in folder.glob("*.py")} | {p.name for p in folder.iterdir() if p.is_dir()}
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in top}
    sys.path.insert(0, str(folder))
    try:
        yield SimpleNamespace(**{n: importlib.import_module(n) for n in names})
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(folder))
        for k in list(sys.modules):
            if k.split(".")[0] in top:
                del sys.modules[k]
        sys.modules.update(saved)


def load_script_defs(path, stop_marker: str) -> dict:
    """Execute only the part of a SCRIPT file (imports, classes, functions) that precedes
    ``stop_marker`` (the first line of its top-level script body), without touching the file.
    Needed when the original puts reusable classes and `parse_args([])`/`.cuda()` script code
    in the same file. Returns the namespace."""
    path = Path(path)
    src = path.read_text()
    i = src.find(stop_marker)
    if i < 0:
        raise RuntimeError(f"marker {stop_marker!r} not found in {path}; original file changed?")
    ns = {"__name__": f"_defs_{path.stem}", "__file__": str(path)}
    exec(compile(src[:i], str(path), "exec"), ns)
    return ns
