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

from dataset_loader import DatasetError, available_datasets, default_root, load_dataset
from methods import get_method, list_methods


def run_one(data, method, ratio, seed, out_dir, device, method_kwargs=None):
    distiller = get_method(method)(device=device, **(method_kwargs or {}))
    out, info = distiller.run(data, ratio, seed)
    tag = f"{data.name}_{method}_r{ratio}_s{seed}"
    os.makedirs(out_dir, exist_ok=True)
    if out is not None:
        torch.save(out, os.path.join(out_dir, tag + ".pt"))
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"[distill] {tag}: {info['status']} ({info.get('seconds', 0):.1f}s)"
          + (f" nodes={info['num_nodes']} edges={info['num_edges']}" if out is not None else ""))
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
    p.add_argument("--split", default="none", choices=["none", "auto", "public", "random"],
                   help="none (default): distill on ALL nodes/labels, no masks")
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
        data = load_dataset(a.dataset, root=a.root or default_root(), split=a.split, seed=a.seed)
    except DatasetError as e:
        print(f"[distill] dataset error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if a.ratio is not None:
        ratios = [a.ratio]
    elif a.common_ratios:
        from common.ratios import COMMON_RATIOS
        ratios = list(COMMON_RATIOS)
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
