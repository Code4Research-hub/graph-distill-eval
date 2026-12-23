"""CLI: dataset loader -> choose method -> choose ratio -> distill -> save PyG graph.

  python distill.py --list
  python distill.py --dataset cora --method gcond --ratio 0.026 --seed 0
  python distill.py --dataset cora --method gcond --all-ratios      # method-native ratios
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from dataset_loader import (DatasetError, available_datasets, default_root, load_dataset,
                            save_node_sets)
from methods import get_method, list_methods


def run_one(data, method, ratio, seed, out_dir, device, method_kwargs=None):
    distiller = get_method(method)(device=device, **(method_kwargs or {}))
    out, info = distiller.run(data, ratio, seed)
    tag = f"{data.name}_{method}_r{ratio}_s{seed}"
    m = data.meta   # node sets are method-independent: saved once, reused by the downstream phase
    sets = os.path.join(os.path.dirname(os.path.dirname(out_dir.rstrip("/"))), "node_sets",
                        f"{data.name}_{data.node_mode}_{m['heldout_hash']}.pt")
    if not os.path.exists(sets):
        save_node_sets(data, sets)
    os.makedirs(out_dir, exist_ok=True)
    if out is not None:
        torch.save(out, os.path.join(out_dir, tag + ".pt"))
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"[distill] {tag}: {info['status']} ({info.get('seconds', 0):.1f}s)"
          + (f" nodes={info['num_nodes']} (asked {info['n_syn_requested']}) edges={info['num_edges']} "
             f"bytes={info['size']['total_bytes']:,} ({info['byte_ratio']:.4f} of real)" if out is not None else ""))
    return info


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--method")
    p.add_argument("--ratio", type=float)
    p.add_argument("--all-ratios", action="store_true",
                   help="run every ratio the method defines for this dataset")
    p.add_argument("--common-ratios", action="store_true",
                   help="run the shared numeric grid in common/ratios.py (same numbers for "
                        "every method; each method keeps its own ratio definition)")
    p.add_argument("--method-kwargs", default=None,
                   help="JSON string or @file.json passed to the method (e.g. hparams)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--node-mode", default="heldout", choices=["heldout", "all", "split"],
                   help="which nodes' labels distillation may use: heldout (default, fixed seeded held-out "
                        "set), all, or split (original public train split)")
    p.add_argument("--heldout-frac", type=float, default=0.20, help="held-out fraction (guess default)")
    p.add_argument("--heldout-seed", type=int, default=0, help="fixed seed of the held-out set")
    p.add_argument("--lp-remove-edges", action="store_true",
                   help="link-prediction setting: remove the shared val/test edges from the graph BEFORE distillation "
                        "(otherwise link-prediction results on this distilled graph are flagged leaky)")
    p.add_argument("--lp-val-frac", type=float, default=0.05)
    p.add_argument("--lp-test-frac", type=float, default=0.10)
    p.add_argument("--lp-edge-seed", type=int, default=0, help="fixed seed of the shared edge split")
    p.add_argument("--root", default=None)
    p.add_argument("--out", default="distilled")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    if a.list:
        print("datasets:", available_datasets())
        print("methods :", list_methods() or "none yet")
        return 0
    if not (a.dataset and a.method) or \
            (a.ratio is None and not a.all_ratios and not a.common_ratios):
        p.error("need --dataset, --method and one of --ratio / --all-ratios / --common-ratios")
    kw = {}
    if a.method_kwargs:
        kw = json.load(open(a.method_kwargs[1:])) if a.method_kwargs.startswith("@") \
            else json.loads(a.method_kwargs)
    try:
        data = load_dataset(a.dataset, root=a.root or default_root(), node_mode=a.node_mode,
                            heldout_frac=a.heldout_frac, heldout_seed=a.heldout_seed, seed=a.seed,
                            lp_remove_edges=a.lp_remove_edges, lp_val_frac=a.lp_val_frac,
                            lp_test_frac=a.lp_test_frac, lp_edge_seed=a.lp_edge_seed)
    except DatasetError as e:
        print(f"[distill] dataset error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if a.ratio is not None:
        ratios = [a.ratio]
    elif a.common_ratios:
        from common.ratios import COMMON_RATIOS
        ratios = list(COMMON_RATIOS.get(data.name, []))
    else:
        ratios = get_method(a.method)(device=a.device, **kw).supported_ratios(data.name)
    if not ratios:
        print(f"[distill] {a.method} defines no ratios for {data.name}", file=sys.stderr)
        return 2
    for r in ratios:
        run_one(data, a.method, r, a.seed, os.path.join(a.out, a.method, data.name), a.device, kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
