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
from pathlib import Path
from types import SimpleNamespace


@contextlib.contextmanager
def isolated_import(folder, names):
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
