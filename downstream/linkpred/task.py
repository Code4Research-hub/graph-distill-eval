"""Link prediction (task 3). Protocol of the authors' link_pred*.py (original_gcgp_linkpred/), unified for all methods and with the
test-edge leak removed. See DOCUMENTATION.md for every difference and the project-level choices.

Per evaluation seed:
  train   a 2-layer GCN (128 -> 64, ReLU, dropout 0.5, dot-product decoder) on the TRAINING graph (the distilled graph, or the real
          graph's TRAIN edges for the full-graph baseline); loss = BCE on positives + BCE on an equal number of freshly sampled
          negatives each epoch (300 epochs, Adam lr 1e-3);
  select  every 20 epochs: AUC on the shared validation edges; the best-validation state is kept;
  score   AUC (as the original) and average precision on the shared test edges, encoding the REAL graph with TRAIN edges only
          (validation and test alike; the original encodes with the test positives as the message-passing graph, which leaks).
One rule for positives/negatives that covers sparse binary and dense weighted graphs (OUR choice, flagged in the result):
  edge  = an off-diagonal entry with weight w > 0; target t = w / max positive weight (binary graph: t = 1 = the original);
  non-edge = any other off-diagonal pair (w <= 0 or absent); negatives are sampled uniformly from non-edges, as many as edges.
Statuses besides ok/OOM: NO_TRAIN_EDGES (the training graph has no edge with w > 0) and NO_NEGATIVES (it has no non-edge).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import GCNConv

from common.edges import make_edge_split, train_graph_edges
from common.lightgnn import RealOps, get_ops
from common.features import apply_feature_norm, default_mode, fit_feature_norm
from ..base import EvalError, is_oom, oom_result, register


@dataclass
class LinkPredConfig:
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4)
    epochs: int = 300
    lr: float = 1e-3
    hidden: int = 128
    out: int = 64
    dropout: float = 0.5
    eval_every: int = 20
    val_frac: float = 0.05
    test_frac: float = 0.10
    edge_seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    allow_leaky: bool = True            # LP on a graph distilled from the FULL graph is reported, flagged leaky
    time_limit: Optional[float] = None  # seconds for ONE evaluation (all seeds), None = no limit; exceeded -> status TIMEOUT (checked once per epoch)
    time_limit_source: str = ""         # where the limit came from (stored in the result)
    light_inference: bool = True        # real-graph encode as sparse products (common/lightgnn.py), same maths, no per-edge vectors
    extra: dict = field(default_factory=dict)


class LPModel(torch.nn.Module):
    """LinkPredictionModel of the original scripts. `normalized`: the graph's weights are already the propagation operator."""
    def __init__(self, i, h, o, p, normalized=False):
        super().__init__()
        self.conv1, self.conv2, self.p = GCNConv(i, h), GCNConv(h, o), p
        if normalized:
            self.conv1.normalize = self.conv2.normalize = False

    def encode(self, x, ei, ew=None):
        x = F.relu(self.conv1(x, ei, ew))
        x = F.dropout(x, p=self.p, training=self.training)
        return self.conv2(x, ei, ew)

    @staticmethod
    def decode(z, ei, chunk=2_000_000):
        if ei.size(1) <= chunk:
            return (z[ei[0]] * z[ei[1]]).sum(-1)
        return torch.cat([(z[ei[0, i:i + chunk]] * z[ei[1, i:i + chunk]]).sum(-1) for i in range(0, ei.size(1), chunk)])

    def encode_real(self, x, ops):                       # eval-mode encode on the real graph, memory-light (common/lightgnn.py)
        return ops.gcn(self.conv2, F.relu(ops.gcn(self.conv1, x, base=True)))


def edge_targets(edge_index, edge_weight, n):
    """edges with w > 0 (off-diagonal) and soft targets in (0,1]; plus the sorted codes of the positive pairs"""
    ei = edge_index
    w = torch.ones(ei.size(1)) if edge_weight is None else edge_weight.float().cpu()
    keep = (ei[0] != ei[1]) & (w > 0)
    ei, w = ei[:, keep], w[keep]
    t = w / w.max() if w.numel() else w
    # a pair counts as an edge in both directions (the dot-product decoder is symmetric): a directed graph's reverse pairs are
    # never sampled as negatives
    code = torch.unique(torch.cat([ei[0].long() * n + ei[1].long(), ei[1].long() * n + ei[0].long()]))
    return ei, t, code


def sample_negatives(k, n, pos_codes, gen):
    """k ordered pairs u != v not in pos_codes (fewer if the graph has fewer non-edges)"""
    got = torch.empty(0, dtype=torch.long)
    avail = n * (n - 1) - pos_codes.numel()
    k = min(k, avail)
    tries = 0
    while got.numel() < k and tries < 50:
        need = int((k - got.numel()) * 1.5) + 32
        u = torch.randint(0, n, (need,), generator=gen)
        v = torch.randint(0, n, (need,), generator=gen)
        c = u * n + v
        c = c[(u != v) & ~torch.isin(c, pos_codes)]
        got = torch.unique(torch.cat([got, c]))
        tries += 1
    got = got[torch.randperm(got.numel(), generator=gen)][:k]
    return torch.stack([got // n, got % n])


DENSE_FRAC = 0.10                       # above this share of all ordered pairs being edges, negatives come from the listed non-edges
MAX_LIST_PAIRS = 400_000_000            # n*n bools (<= 400 MB) for the one-off complement; bigger (and sparse) graphs keep the rejection sampler


class NegPool:
    """Negative sampling for the training graph, built once per evaluation.
    * sparse graph (edge pairs <= DENSE_FRAC of n(n-1), or too big to list): `sample_negatives` unchanged (rejection sampling, same random stream,
      so results are bit-identical to before);
    * dense graph: the non-edges are listed ONCE (sorted ordered pairs u != v not in pos_codes). If k >= #non-edges every epoch uses all of them
      (nothing to sample); otherwise k of them are drawn uniformly WITHOUT replacement each epoch. The old sampler, on dense graphs, needed up to
      50 rejection rounds per epoch, each an isin against all edges, and could stop short of k."""

    def __init__(self, n, pos_codes, k):
        self.n, self.pos_codes, self.k = n, pos_codes, k
        self.mode, self.pool = "rejection", None
        if pos_codes.numel() > DENSE_FRAC * n * (n - 1) and n * n <= MAX_LIST_PAIRS:
            mask = torch.ones(n * n, dtype=torch.bool)
            mask[pos_codes] = False
            mask[::n + 1] = False
            pool = mask.nonzero().flatten()
            del mask
            self.mode = "all" if k >= pool.numel() else "subset"
            self.pool = pool
            self.n_nonedges = int(pool.numel())

    def sampler(self, gen, dev, seed):
        if self.mode == "rejection":
            return lambda: sample_negatives(self.k, self.n, self.pos_codes, gen).to(dev)
        n, pool = self.n, self.pool.to(dev)
        if self.mode == "all":
            neg = torch.stack([pool // n, pool % n])
            return lambda: neg
        g = torch.Generator(device=dev).manual_seed(int(seed))
        k = self.k

        def draw():
            c = pool[torch.randperm(pool.numel(), device=dev, generator=g)[:k]]
            return torch.stack([c // n, c % n])
        return draw


def _auc_ap(model, z, split_pos, split_neg):
    p, q = model.decode(z, split_pos), model.decode(z, split_neg)
    y = np.concatenate([np.ones(p.numel()), np.zeros(q.numel())])
    s = torch.cat([p, q]).sigmoid().cpu().numpy()
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def _summ(runs):
    out = {"runs": runs}
    for k in ("auc", "ap"):
        a = np.array([r[k] for r in runs])
        out[k + "_mean"], out[k + "_std"] = float(a.mean()), float(a.std())
    return out


def auto_time_limit(dataset, node_mode, n_seeds, out_dir, floor=60.0, fallback=1800.0, factor=1.0):
    """(seconds, source). Limit = factor x the measured time of the FULL-graph link-prediction run on the same dataset (read from
    <out_dir>/linkpred/<dataset>_full_<node_mode>.json, then results/linkpred/...), scaled by the number of seeds, never below `floor`
    (small graphs: seconds, noise). No usable reference (missing, or the full run itself failed/OOM) -> `fallback`."""
    import json, os
    for d in dict.fromkeys([out_dir, "results"]):
        f = os.path.join(d, "linkpred", f"{dataset}_full_{node_mode}.json")
        try:
            r = json.load(open(f))
        except (OSError, ValueError):
            continue
        if r.get("status") == "ok" and r.get("seconds"):
            ref_seeds = max(len(r.get("scores", {}).get("runs", [])) or 1, 1)
            t = factor * float(r["seconds"]) * n_seeds / ref_seeds
            return max(float(floor), t), f"{factor:g} x full-graph run ({r['seconds']:.0f} s for {ref_seeds} seeds, {f}), floor {floor:g} s"
        return float(fallback), f"fallback: the full-graph reference {f} has status {r.get('status')}"
    return float(fallback), "fallback: no full-graph reference result found"


@register("linkpred")
class LinkPrediction:
    name = "linkpred"

    def _split(self, real, cfg):
        if getattr(real, "edge_split", None) is not None:
            return real.edge_split
        full = getattr(real, "edge_index_full", real.edge_index)
        return make_edge_split(full, real.num_nodes, cfg.val_frac, cfg.test_frac, cfg.edge_seed)

    def _base(self, real, cfg, sp):
        return {"task": "linkpred", "dataset": real.name, "node_mode": real.node_mode, "edge_split_hash": sp["hash"],
                "val_frac": sp["val_frac"], "test_frac": sp["test_frac"], "edge_seed": sp["edge_seed"],
                "num_train_pairs": int(sp["train_pos"].size(1)), "num_val_pairs": int(sp["val_pos"].size(1)),
                "num_test_pairs": int(sp["test_pos"].size(1)),
                "protocol": "GCN 128-64 dot-product, BCE with re-sampled negatives, 300 ep, val-AUC model selection; real graph "
                            "encoded with TRAIN edges only; edge = weight > 0, target = w/max w, negatives from non-edges",
                "positives_rule": "w>0, soft target w/max_w (binary: 1); negatives uniform over non-edges"}

    def _run(self, train_gr, real, sp, base, cfg):
        t0 = time.time()
        try:
            dev = torch.device(cfg.device)
            n_real = real.num_nodes
            real_ei = train_graph_edges(sp).to(dev)
            rx = apply_feature_norm(real.x, base["_info"], real_ei).float().to(dev)
            ops = get_ops(real_ei, n_real, dev) if cfg.light_inference else None
            if train_gr is None:
                tx, tei, tw, normalized = rx, real_ei, None, False
            else:
                tx, tei, tw, normalized = train_gr(dev)
            n = tx.size(0)
            pos_ei, tgt, pos_codes = edge_targets(tei.cpu(), None if tw is None else tw.cpu(), n)
            base["train_graph"] = {"nodes": int(n), "edges_positive": int(pos_ei.size(1)),
                                   "density": float(pos_codes.numel() / max(n * (n - 1), 1)),
                                   "weighted": tw is not None, "weights_normalized": bool(normalized)}
            if pos_ei.size(1) == 0:
                return {**{k: v for k, v in base.items() if k != "_info"}, "status": "NO_TRAIN_EDGES",
                        "error": "the training graph has no edge with weight > 0: nothing to learn link prediction from",
                        "seconds": time.time() - t0}
            if pos_codes.numel() >= n * (n - 1):
                return {**{k: v for k, v in base.items() if k != "_info"}, "status": "NO_NEGATIVES",
                        "error": "the training graph has no non-edge to sample negatives from",
                        "seconds": time.time() - t0}
            pos_ei, tgt = pos_ei.to(dev), tgt.to(dev)
            mp_w = None if tw is None else (tw if normalized else tw.clamp(min=0)).to(dev)
            tei_d = tei.to(dev)
            sets = {k: sp[k].to(dev) for k in ("val_pos", "val_neg", "test_pos", "test_neg")}
            runs = []
            npool = NegPool(n, pos_codes, pos_ei.size(1))
            base["negative_sampling"] = {"mode": npool.mode, "non_edges": getattr(npool, "n_nonedges", None), "k_per_epoch": int(pos_ei.size(1))}
            for s in cfg.eval_seeds:
                torch.manual_seed(s); np.random.seed(s)
                gen = torch.Generator().manual_seed(int(s))
                draw_neg = npool.sampler(gen, dev, s)
                model = LPModel(tx.size(1), cfg.hidden, cfg.out, cfg.dropout, normalized).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
                best, best_state = -1.0, None
                for ep in range(1, cfg.epochs + 1):
                    if cfg.time_limit and time.time() - t0 > cfg.time_limit:
                        return {**{k: v for k, v in base.items() if k != "_info"}, "status": "TIMEOUT", "seconds": time.time() - t0,
                                "time_limit": cfg.time_limit, "time_limit_source": cfg.time_limit_source, "seeds_completed": len(runs),
                                "stopped_in_seed": int(s), "stopped_at_epoch": ep - 1,
                                "error": f"link prediction exceeded its time limit of {cfg.time_limit:.0f} s ({cfg.time_limit_source}) "
                                         f"after {len(runs)} of {len(cfg.eval_seeds)} seeds (seed {s}, epoch {ep - 1}); not a memory error, no scores"}
                    model.train()
                    opt.zero_grad()
                    neg = draw_neg()
                    z = model.encode(tx, tei_d, mp_w)
                    loss = F.binary_cross_entropy_with_logits(model.decode(z, pos_ei), tgt) + \
                        (F.binary_cross_entropy_with_logits(model.decode(z, neg), torch.zeros(neg.size(1), device=dev))
                         if neg.size(1) else 0.0)
                    loss.backward()
                    opt.step()
                    if ep % cfg.eval_every == 0:
                        model.eval()
                        with torch.no_grad():
                            zr = self._enc_real(model, rx, real_ei, n_real, ops)
                            va = _auc_ap(model, zr, sets["val_pos"], sets["val_neg"])[0]
                        if va > best:
                            best, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    zr = self._enc_real(model, rx, real_ei, n_real, ops)
                    auc, ap = _auc_ap(model, zr, sets["test_pos"], sets["test_neg"])
                runs.append({"auc": auc, "ap": ap, "val_auc": best, "seed": s})
                del model
        except EvalError:
            raise
        except Exception as e:
            if is_oom(e):
                return oom_result({k: v for k, v in base.items() if k != "_info"}, e)
            raise
        base.pop("_info")
        return {**base, "status": "ok", "seconds": time.time() - t0, "scores": _summ(runs)}

    _checked = set()

    @classmethod
    def _enc_real(cls, model, rx, real_ei, n, ops=None):
        """the REAL graph is an ordinary unweighted graph: GCN normalisation, whatever the distilled graph's weights were"""
        if ops is not None:
            if id(ops) not in cls._checked:                  # once per graph: light == PyG on a small subgraph
                def pyg(xs, ei):
                    c1, c2 = model.conv1.normalize, model.conv2.normalize
                    model.conv1.normalize = model.conv2.normalize = True
                    try:
                        return model.encode(xs, ei, None)
                    finally:
                        model.conv1.normalize, model.conv2.normalize = c1, c2
                RealOps.verify(lambda sub, xs: model.encode_real(xs, sub), pyg, rx[:400], real_ei, n, rx.device)
                cls._checked.add(id(ops))
            return model.encode_real(rx, ops)
        c1, c2 = model.conv1.normalize, model.conv2.normalize
        model.conv1.normalize = model.conv2.normalize = True
        try:
            return model.encode(rx, real_ei, None)
        finally:
            model.conv1.normalize, model.conv2.normalize = c1, c2

    def run_distilled(self, distilled, real, cfg: LinkPredConfig = LinkPredConfig()):
        sp = self._split(real, cfg)
        meta = distilled.meta
        h = meta.get("edge_split_hash")
        if h is not None and h != sp["hash"]:
            raise EvalError(f"edge split of the distilled graph ({h}) differs from the evaluation split ({sp['hash']}); use the "
                            f"same --lp-* options for distill.py and evaluate.py")
        leaky = not bool(meta.get("lp_edges_removed", False))
        if leaky and not cfg.allow_leaky:
            raise EvalError("distilled from the full graph: held-out edges influenced it; pass allow_leaky=True to report anyway")
        base = self._base(real, cfg, sp)
        base.update(kind="distilled", method=meta.get("method"), ratio=meta.get("ratio"), distill_seed=meta.get("seed"),
                    syn_nodes=int(distilled.x.size(0)), syn_edges=int(distilled.edge_index.size(1)),
                    size=meta.get("size"), byte_ratio=meta.get("byte_ratio"),
                    leaky=leaky, lp_edges_removed=not leaky,
                    leak_note=("distilled from the FULL graph: validation/test edges were visible to distillation" if leaky
                               else "validation/test edges were removed before distillation"))
        info = getattr(distilled, "feat_norm", None)
        if info is None:
            info = fit_feature_norm(real.x, default_mode(real.name), real.distill_mask)
            base["feat_norm_warning"] = "distilled graph carries no feat_norm; used dataset default"
        base["feat_norm"], base["_info"] = info["mode"], info
        normalized = bool(getattr(distilled, "edge_weight_is_normalized", False))
        ew0 = getattr(distilled, "edge_weight", None)

        def train_gr(dev):
            return (distilled.x.float().to(dev), distilled.edge_index.to(dev),
                    None if ew0 is None else ew0.float().to(dev), normalized)
        return self._run(train_gr, real, sp, base, cfg)

    def run_full(self, real, cfg: LinkPredConfig = LinkPredConfig(), feat_norm: str = "auto"):
        sp = self._split(real, cfg)
        base = self._base(real, cfg, sp)
        mode = default_mode(real.name) if feat_norm == "auto" else feat_norm
        base.update(kind="full_graph", method="full", ratio=1.0, feat_norm=mode, leaky=False, lp_edges_removed=True,
                    leak_note="trained on the real graph's TRAIN edges (all of them), val/test edges unseen",
                    _info=fit_feature_norm(real.x, mode, real.distill_mask))
        return self._run(None, real, sp, base, cfg)
