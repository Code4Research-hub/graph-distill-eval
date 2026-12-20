"""Common scaffolding for downstream tasks (node classification, node clustering, link prediction).

Every task exposes two entry points so the SAME protocol runs on a distilled graph and on the full
graph (baseline for comparison):
    run_distilled(distilled, real, cfg) -> dict
    run_full(real, cfg)                 -> dict
Both return a json-able result with status 'ok' | 'OOM'. Tasks are registered in TASKS.
"""
from __future__ import annotations

import gc
import json
import os
import traceback
from typing import Callable, Dict

import torch


class EvalError(Exception):
    """Evaluation protocol violated (e.g. leaky node set, node-set hash mismatch)."""


def oom_result(base: dict, exc: BaseException) -> dict:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print(f"[OOM] {base.get('task')} {base.get('dataset')}: {type(exc).__name__}: {str(exc)[:300]}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {**base, "status": "OOM", "oom_type": type(exc).__name__, "oom_message": str(exc)[:500],
            "oom_traceback_tail": tb[-1500:]}


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)) or \
        (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())


def save_result(res: dict, out_dir: str, tag: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, tag + ".json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=str)
    return path


TASKS: Dict[str, Callable] = {}


def register(name):
    def deco(cls):
        TASKS[name] = cls
        return cls
    return deco


def check_same_node_sets(distilled, real):
    meta = getattr(distilled, "meta", {})
    if meta.get("heldout_hash") != real.meta["heldout_hash"] or distilled.node_mode != real.node_mode:
        raise EvalError(f"held-out set / node_mode of the distilled graph ({distilled.node_mode}, "
                        f"{meta.get('heldout_hash')}) differs from the real graph's ({real.node_mode}, "
                        f"{real.meta['heldout_hash']}). Load the real graph with the same node_mode, "
                        f"heldout_frac and heldout_seed.")


def heldout_test_nodes(real, allow_leaky: bool = False):
    """Nodes a label-based score may use: the held-out set ('split': public test). 'all' is refused."""
    if real.node_mode == "split":
        return real.test_mask.nonzero(as_tuple=True)[0]
    if real.node_mode == "all":
        if not allow_leaky:
            raise EvalError("node_mode='all' has no held-out nodes: label-based scores would use nodes whose labels "
                            "distillation saw. Use heldout/split, or allow_leaky=True (results flagged leaky).")
        return torch.arange(real.num_nodes)
    return real.heldout_mask.nonzero(as_tuple=True)[0]
