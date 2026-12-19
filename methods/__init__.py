"""Method registry. A method is any sub-folder ``methods/<name>/adapter.py`` that defines
``Distiller``. Folders starting with '_' (e.g. _template) are ignored.
Add a method = drop a folder in; nothing here needs editing."""
from __future__ import annotations

import importlib
import pkgutil
from typing import Dict, Type

from .base import BaseDistiller, DistillationOOM  # noqa: F401


def discover() -> Dict[str, str]:
    """name -> module path, without importing the (possibly heavy) method code."""
    return {m.name: f"{__name__}.{m.name}.adapter"
            for m in pkgutil.iter_modules(__path__)
            if m.ispkg and not m.name.startswith("_")}


def list_methods() -> list[str]:
    return sorted(discover())


def get_method(name: str) -> Type[BaseDistiller]:
    found = discover()
    if name not in found:
        raise KeyError(f"Unknown method {name!r}. Available: {sorted(found) or 'none yet'}")
    cls = importlib.import_module(found[name]).Distiller
    cls.name = cls.name or name
    return cls
