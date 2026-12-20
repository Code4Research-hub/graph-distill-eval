"""python tests/test_nc.py  (CPU, Cora, few epochs)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch_geometric.data import Data
from dataset_loader import load_dataset
from downstream.base import EvalError
from downstream.nc.task import NodeClassification, NCConfig, make_eval_sets
from methods.base import BaseDistiller
from torch_geometric.utils import subgraph

CFG = NCConfig(epochs=8, eval_seeds=(0, 1), device="cpu")


class Dummy(BaseDistiller):
    name = "dummy"
    def distill_raw(self, data, ratio, seed):
        idx = data.distill_mask.nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel())[:int(ratio * data.num_nodes)]]
        ei, _ = subgraph(idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
        return data.x[idx], ei, data.y[idx]
    def to_pyg(self, raw, data):
        return Data(x=raw[0], edge_index=raw[1], y=raw[2])


def test_sets_never_overlap_heldout():
    real = load_dataset("cora", verbose=False)
    tr, va, te = make_eval_sets(real, CFG)
    assert not (set(tr.tolist()) & set(te.tolist())) and not (set(va.tolist()) & set(te.tolist()))
    assert not (set(tr.tolist()) & set(va.tolist()))
    assert set(te.tolist()) == set(real.heldout_mask.nonzero(as_tuple=True)[0].tolist())


def test_full_and_distilled():
    real = load_dataset("cora", verbose=False)
    nc = NodeClassification()
    r = nc.run_full(real, CFG)
    assert r["status"] == "ok" and r["models"]["GCN"]["test_acc_mean"] > 0.14
    out, info = Dummy(device="cpu").run(real, 0.1, seed=0)
    r = nc.run_distilled(out, real, CFG)
    assert r["status"] == "ok" and set(r["models"]) == {"GCN", "GAT", "GIN"} and "feat_norm_warning" in r
    # GDEM-style: dense, weighted, already-normalized adjacency + feat_norm
    n = 30
    A = torch.rand(n, n); A = (A + A.T) / 2; A = A / A.sum(1, keepdim=True)
    ei = A.nonzero(as_tuple=False).T
    g = Data(x=torch.randn(n, real.x.size(1)), y=torch.randint(0, 7, (n,)), edge_index=ei,
             edge_weight=A[ei[0], ei[1]], num_nodes=n)
    g.edge_weight_is_normalized = True; g.node_mode = real.node_mode
    g.feat_norm = {"mode": "row"}; g.meta = dict(method="gdem", ratio=0.01, seed=0, heldout_hash=real.meta["heldout_hash"])
    r = nc.run_distilled(g, real, CFG)
    assert r["status"] == "ok" and r["feat_norm"] == "row"
    g.meta["heldout_hash"] = "bad"
    try: nc.run_distilled(g, real, CFG)
    except EvalError: pass
    else: raise AssertionError


def test_all_mode_refused():
    real = load_dataset("cora", node_mode="all", verbose=False)
    try: NodeClassification().run_full(real, CFG)
    except EvalError: return
    raise AssertionError


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
