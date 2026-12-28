"""Node classification, following Bonsai's protocol (train_bonsai.py, train_backend_pyg):
train a 2-layer GNN on the (distilled) graph with cross-entropy, Adam (PyG default lr 1e-3, no weight decay),
full-batch; every epoch run the model on the REAL graph, keep the weights of the epoch with the best accuracy on
a validation node set, report accuracy on the test node set with those weights.

What differs from Bonsai (on purpose):
 * Bonsai makes its own random 80/20 test split (seed 42). Here the TEST set is our saved held-out set (nodes whose
   labels distillation never saw), so evaluation can not be contaminated by distillation. Validation nodes are a
   seeded 30% of the NON-held-out nodes (Bonsai's ratio), never the held-out ones. node_mode 'split': public val/test.
   node_mode 'all' has no held-out nodes -> refused unless allow_leaky=True.
 * several model-init seeds are run and averaged; tensorboard/profiling/timing removed.
 * the real graph's features go through the same transform the method used (distilled.feat_norm).
Full-graph baseline (run_full): same model, same epochs/selection, trained on the real graph with the labels of the
non-held-out, non-validation nodes only; tested on the same held-out nodes.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from common.lightgnn import RealOps, get_ops
from common.features import apply_feature_norm, default_mode, fit_feature_norm
from ..base import EvalError, is_oom, oom_result, register
from .models import MODELS, default_hidden


@dataclass
class NCConfig:
    models: Sequence[str] = ("GCN", "GAT", "GIN")
    epochs: int = 200            # Bonsai takes -ne on the CLI; no default in the code -> GUESS
    lr: float = 1e-3             # torch.optim.Adam default, as in Bonsai
    weight_decay: float = 0.0
    hidden: Optional[int] = None  # None -> Bonsai rule (1024 for flickr/arxiv/reddit else 128)
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4)
    val_frac: float = 0.3         # of the non-held-out nodes (Bonsai: ~30% of its non-test pool)
    val_seed: int = 0
    allow_leaky: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    light_inference: bool = True   # real-graph forward as sparse products (common/lightgnn.py), same maths, no per-edge vectors


def make_eval_sets(real, cfg: NCConfig):
    """Returns train_idx (used only by the full-graph baseline), val_idx, test_idx (LongTensors)."""
    n = real.num_nodes
    if real.node_mode == "split":
        return (real.train_mask.nonzero(as_tuple=True)[0], real.val_mask.nonzero(as_tuple=True)[0],
                real.test_mask.nonzero(as_tuple=True)[0])
    if real.node_mode == "all" and not cfg.allow_leaky:
        raise EvalError("node_mode='all' has no held-out nodes: a test on them would use nodes whose labels "
                        "distillation saw. Use node_mode heldout/split, or allow_leaky=True (results are leaky).")
    pool = real.distill_mask.nonzero(as_tuple=True)[0]
    g = torch.Generator().manual_seed(cfg.val_seed)
    perm = pool[torch.randperm(pool.numel(), generator=g)]
    k = max(1, int(round(pool.numel() * cfg.val_frac)))
    val, train = perm[:k], perm[k:]
    if real.node_mode == "all":                                   # leaky mode: test = everything not in val
        test = torch.ones(n, dtype=torch.bool)
        test[val] = False
        return train, val, test.nonzero(as_tuple=True)[0]
    return train, val, real.heldout_mask.nonzero(as_tuple=True)[0]


def _graph(x, ei, ew, y, dev, normalized, y_soft=None):
    return dict(x=x.to(dev), ei=ei.to(dev), ew=None if ew is None else ew.to(dev), y=y.to(dev),
                normalized=normalized, y_soft=None if y_soft is None else y_soft.to(dev))


_CHECKED = set()


def _real_forward(model, real_g):
    ops = real_g.get("ops")
    if ops is None:
        return model(real_g["x"], real_g["ei"], None, normalized=False)
    key = (type(model).__name__, id(ops))
    if key not in _CHECKED:                                   # once per model type and graph: light == PyG on a small subgraph
        RealOps.verify(lambda sub, xs: model.forward_real(xs, sub), lambda xs, ei: model(xs, ei, None, normalized=False),
                       real_g["x"][:400], real_g["ei"], real_g["x"].size(0), real_g["x"].device)
        _CHECKED.add(key)
    return model.forward_real(real_g["x"], ops)


def _fit(model_name, train_g, real_g, loss_idx, val_idx, test_idx, nclasses, hidden, cfg, seed):
    torch.manual_seed(seed)
    dev = cfg.device
    model = MODELS[model_name](train_g["x"].size(1), nclasses, hidim=hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_idx, val_idx, test_idx = loss_idx.to(dev), val_idx.to(dev), test_idx.to(dev)
    best_val, best_ep, weights = -1.0, -1, None
    for ep in range(cfg.epochs):
        model.train()
        out = model(train_g["x"], train_g["ei"], train_g["ew"], normalized=train_g["normalized"])
        if train_g.get("y_soft") is not None:       # soft labels: cross-entropy with the soft target distribution
            loss = -(train_g["y_soft"][loss_idx] * F.log_softmax(out[loss_idx], 1)).sum(1).mean()
        else:
            loss = F.cross_entropy(out[loss_idx], train_g["y"][loss_idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = _real_forward(model, real_g)
            acc = (out[val_idx].argmax(1) == real_g["y"][val_idx]).float().mean().item()
        if acc > best_val:
            best_val, best_ep, weights = acc, ep, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    model.eval()
    with torch.no_grad():
        out = _real_forward(model, real_g)
        test_acc = (out[test_idx].argmax(1) == real_g["y"][test_idx]).float().mean().item()
    return {"seed": seed, "test_acc": test_acc, "val_acc": best_val, "best_epoch": best_ep}


def _summarize(runs):
    a = np.array([r["test_acc"] for r in runs])
    return {"test_acc_mean": float(a.mean()), "test_acc_std": float(a.std()), "runs": runs}


@register("nc")
class NodeClassification:
    name = "nc"

    def _common(self, real, cfg):
        train_idx, val_idx, test_idx = make_eval_sets(real, cfg)
        base = {"task": "nc", "dataset": real.name, "node_mode": real.node_mode,
                "heldout_hash": real.meta["heldout_hash"], "num_val": int(val_idx.numel()),
                "num_test": int(test_idx.numel()), "config": {**asdict(cfg), "models": list(cfg.models),
                                                              "eval_seeds": list(cfg.eval_seeds)},
                "leaky": bool(real.node_mode == "all")}
        return train_idx, val_idx, test_idx, base

    def run_distilled(self, distilled, real, cfg: NCConfig = NCConfig(), feat_norm_override=None):
        meta = distilled.meta
        if meta.get("heldout_hash") != real.meta["heldout_hash"] or distilled.node_mode != real.node_mode:
            raise EvalError(f"held-out set / node_mode of the distilled graph ({distilled.node_mode}, "
                            f"{meta.get('heldout_hash')}) differs from the real graph's ({real.node_mode}, "
                            f"{real.meta['heldout_hash']}). Load the real graph with the same node_mode, "
                            f"heldout_frac and heldout_seed.")
        train_idx, val_idx, test_idx, base = self._common(real, cfg)
        base.update(kind="distilled", method=meta.get("method"), ratio=meta.get("ratio"),
                    distill_seed=meta.get("seed"), syn_nodes=int(distilled.x.size(0)),
                    syn_edges=int(distilled.edge_index.size(1)),
                    soft_labels=getattr(distilled, "y_soft", None) is not None,
                    size=meta.get("size"), byte_ratio=meta.get("byte_ratio"))
        info = getattr(distilled, "feat_norm", None) or feat_norm_override
        if info is None:
            info = fit_feature_norm(real.x, default_mode(real.name), real.distill_mask)
            base["feat_norm_warning"] = "distilled graph carries no feat_norm; used dataset default"
        base["feat_norm"] = info["mode"]
        t0 = time.time()
        try:
            dev = cfg.device
            real_g = _graph(apply_feature_norm(real.x, info, real.edge_index), real.edge_index, None, real.y, dev, False)
            if cfg.light_inference:
                real_g["ops"] = get_ops(real.edge_index, real.num_nodes, dev)
            ew = getattr(distilled, "edge_weight", None)
            train_g = _graph(distilled.x, distilled.edge_index, ew, distilled.y, dev,
                             bool(getattr(distilled, "edge_weight_is_normalized", False)),
                             getattr(distilled, "y_soft", None))
            lm = getattr(distilled, "loss_mask", None)             # methods that SELECT real nodes (Bonsai): loss on the labelled nodes only
            loss_idx = torch.arange(distilled.x.size(0)) if lm is None else lm.nonzero(as_tuple=True)[0]
            base["loss_nodes"] = int(loss_idx.numel())
            res = {}
            for m in cfg.models:
                hid = cfg.hidden or default_hidden(real.name)
                runs = [_fit(m, train_g, real_g, loss_idx, val_idx, test_idx, real.num_classes, hid, cfg, s)
                        for s in cfg.eval_seeds]
                res[m] = _summarize(runs)
            return {**base, "status": "ok", "seconds": time.time() - t0, "models": res}
        except Exception as e:
            if is_oom(e):
                return oom_result(base, e)
            raise

    def run_full(self, real, cfg: NCConfig = NCConfig(), feat_norm: str = "auto"):
        train_idx, val_idx, test_idx, base = self._common(real, cfg)
        base.update(kind="full_graph", method="full", ratio=1.0)
        mode = default_mode(real.name) if feat_norm == "auto" else feat_norm
        info = fit_feature_norm(real.x, mode, real.distill_mask)
        base["feat_norm"] = mode
        t0 = time.time()
        try:
            g = _graph(apply_feature_norm(real.x, info, real.edge_index), real.edge_index, None, real.y, cfg.device, False)
            if cfg.light_inference:
                g["ops"] = get_ops(real.edge_index, real.num_nodes, cfg.device)
            res = {}
            for m in cfg.models:
                hid = cfg.hidden or default_hidden(real.name)
                runs = [_fit(m, g, g, train_idx, val_idx, test_idx, real.num_classes, hid, cfg, s)
                        for s in cfg.eval_seeds]
                res[m] = _summarize(runs)
            return {**base, "status": "ok", "seconds": time.time() - t0, "models": res}
        except Exception as e:
            if is_oom(e):
                return oom_result(base, e)
            raise
