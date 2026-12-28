"""Downstream evaluation of distilled graphs, or of the FULL graph as a baseline.

  python evaluate.py --task nc --dataset cora --method gdem --ratio 0.02 --seed 0
  python evaluate.py --task nc --dataset cora --full                       # full-graph baseline
Node-set options must match those used for distillation (checked via the held-out hash).
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

from dataset_loader import DatasetError, default_root, load_dataset
from downstream.base import EvalError, TASKS, save_result
import downstream.nc.task  # noqa: F401  (registers 'nc')
import downstream.clustering.task  # noqa: F401  (registers 'clustering')
import downstream.linkpred.task  # noqa: F401  (registers 'linkpred')
import downstream.gwcca.task  # noqa: F401  (registers 'gwcca', optional GNN-free score)


def pm(s, k):
    return f"{s[k + '_mean']:.4f}±{s[k + '_std']:.4f}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="nc", choices=sorted(TASKS))
    p.add_argument("--dataset", required=True)
    p.add_argument("--full", action="store_true", help="evaluate the real graph itself (baseline)")
    p.add_argument("--method"); p.add_argument("--ratio", type=float); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--distilled-dir", default="distilled")
    p.add_argument("--node-mode", default="heldout", choices=["heldout", "all", "split"])
    p.add_argument("--heldout-frac", type=float, default=0.20)
    p.add_argument("--heldout-seed", type=int, default=0)
    p.add_argument("--lp-remove-edges", action="store_true",
                   help="same flag as distill.py: the graph had its val/test edges removed before distillation")
    p.add_argument("--lp-val-frac", type=float, default=0.05)
    p.add_argument("--lp-test-frac", type=float, default=0.10)
    p.add_argument("--lp-edge-seed", type=int, default=0)
    p.add_argument("--root", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--models", nargs="+", default=["GCN", "GAT", "GIN"], help="nc only")
    p.add_argument("--epochs", type=int, default=200, help="nc only")
    p.add_argument("--task-kwargs", default=None,
                   help='JSON for the task config, e.g. clustering: \'{"epochs_p1": 100, "overrides": {"hidden_dim": 128}}\'')
    p.add_argument("--eval-seeds", type=int, default=5, help="number of model-init seeds 0..n-1")
    p.add_argument("--allow-leaky", action="store_true")
    p.add_argument("--time-limit", default="auto",
                   help="linkpred on DISTILLED graphs only: 'auto' = the measured time of the full-graph linkpred run on the same dataset "
                        "(<out>/linkpred/<ds>_full_*.json, else results/), 'off', or seconds. Over the limit -> status TIMEOUT")
    p.add_argument("--time-limit-floor", type=float, default=60.0, help="auto: never less than this many seconds")
    p.add_argument("--time-limit-fallback", type=float, default=1800.0,
                   help="auto: seconds when no usable full-graph reference exists (missing, or it failed/OOM)")
    a = p.parse_args(argv)
    if not a.full and (a.method is None or a.ratio is None):
        p.error("need --method and --ratio, or --full")
    try:
        real = load_dataset(a.dataset, root=a.root or default_root(), node_mode=a.node_mode,
                            heldout_frac=a.heldout_frac, heldout_seed=a.heldout_seed,
                            lp_remove_edges=a.lp_remove_edges, lp_val_frac=a.lp_val_frac,
                            lp_test_frac=a.lp_test_frac, lp_edge_seed=a.lp_edge_seed)
    except DatasetError as e:
        print(f"[evaluate] dataset error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    task = TASKS[a.task]()
    import json
    from downstream.clustering.task import ClusteringConfig
    from downstream.gwcca.task import GwccaConfig
    from downstream.linkpred.task import LinkPredConfig
    from downstream.nc.task import NCConfig
    extra = json.loads(a.task_kwargs) if a.task_kwargs else {}
    if a.task == "nc":
        cfg = NCConfig(models=tuple(a.models), epochs=a.epochs, eval_seeds=tuple(range(a.eval_seeds)),
                       allow_leaky=a.allow_leaky, **extra)
    elif a.task == "gwcca":
        cfg = GwccaConfig(n_ref_seeds=a.eval_seeds, allow_leaky=a.allow_leaky, **extra)
    elif a.task == "linkpred":
        cfg = LinkPredConfig(eval_seeds=tuple(range(a.eval_seeds)), val_frac=a.lp_val_frac, test_frac=a.lp_test_frac,
                             edge_seed=a.lp_edge_seed, **extra)
        if not a.full and a.time_limit != "off" and cfg.time_limit is None:
            if a.time_limit == "auto":
                from downstream.linkpred.task import auto_time_limit
                cfg.time_limit, cfg.time_limit_source = auto_time_limit(real.name, real.node_mode, a.eval_seeds, a.out,
                                                                        a.time_limit_floor, a.time_limit_fallback)
            else:
                cfg.time_limit, cfg.time_limit_source = float(a.time_limit), "--time-limit"
            print(f"[linkpred] time limit {cfg.time_limit:.0f} s ({cfg.time_limit_source})")
    else:
        cfg = ClusteringConfig(eval_seeds=tuple(range(a.eval_seeds)), allow_leaky=a.allow_leaky, **extra)
    try:
        if a.full:
            res, tag = task.run_full(real, cfg), f"{real.name}_full_{real.node_mode}"
        else:
            path = os.path.join(a.distilled_dir, a.method, real.name,
                                f"{real.name}_{a.method}_r{a.ratio}_s{a.seed}.pt")
            if not os.path.exists(path):
                print(f"[evaluate] no distilled graph at {path} (status OOM/NO_CONFIG, or not run)", file=sys.stderr)
                return 2
            res = task.run_distilled(torch.load(path, weights_only=False), real, cfg)
            tag = f"{real.name}_{a.method}_r{a.ratio}_s{a.seed}_{real.node_mode}"
    except EvalError as e:
        print(f"[evaluate] protocol error: {e}", file=sys.stderr)
        return 3
    save_result(res, os.path.join(a.out, a.task), tag)
    if res["status"] == "ok" and a.task == "nc":
        for m, r in res["models"].items():
            print(f"[{a.task}] {tag} {m}: test acc {r['test_acc_mean']:.4f} +- {r['test_acc_std']:.4f}")
    elif res["status"] == "ok" and a.task == "gwcca":
        for vn, v in res["variants"].items():
            for d in res["ds"]:
                r = v["references"]
                print(f"[gwcca] {tag} [{vn}] d={d}: S2 {v['scores'][d]['S2']:.3f} S1 {v['scores'][d]['S1']:.3f} | S2 refs: "
                      + " ".join(f"{k}={r[k][d]['S2_mean']:.3f}" for k in r)
                      + (" | UNRELIABLE (n_syn<%d)" % res["min_nodes"] if res["small_graph_unreliable"] else ""))
        for note in res["notes"]:
            print(f"[gwcca] note: {note}")
    elif res["status"] == "ok" and a.task == "linkpred":
        s = res["scores"]
        print(f"[{a.task}] {tag}: AUC {pm(s, 'auc')} AP {pm(s, 'ap')}"
              + (" (LEAKY: distilled from the full graph)" if res.get("leaky") else ""))
    elif res["status"] == "ok":
        s = res["scores"]
        print(f"[{a.task}] {tag}: ACC {pm(s, 'acc')} NMI {pm(s, 'nmi')} ARI {pm(s, 'ari')} "
              f"F1 {pm(s, 'f1')} Q {pm(s, 'modularity')} (config {res['config_source']}; {len(s['runs'])} seeds)")
    else:
        print(f"[{a.task}] {tag}: {res['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
