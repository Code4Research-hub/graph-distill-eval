"""python tests/test_size.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch_geometric.data import Data
from common.ratios import too_few_nodes, COMMON_RATIOS
from common.size import graph_size
from dataset_loader import load_dataset
from methods.base import BaseDistiller
from downstream.nc.task import NodeClassification, NCConfig


def test_graph_size_conventions():
    x = torch.ones(4, 3)
    ei = torch.tensor([[0, 1, 1, 2, 2, 2], [1, 0, 2, 1, 2, 2]])        # edges 0-1, 1-2, self loop 2 (dup entry)
    s = graph_size(x, ei, None, torch.zeros(4).long())
    assert s["num_edges"] == 3 and s["edge_bytes"] == 3 * 8 and s["feature_bytes"] == 4 * 3 * 4
    assert s["total_bytes"] == 24 + 48 and s["label_bytes"] == 16
    w = torch.tensor([.5, .5, .2, .2, 1., 1.])
    s = graph_size(x, ei, w, None, torch.full((4, 5), .2))
    assert s["weighted"] and s["edge_bytes"] == 3 * 12 and s["label_bytes"] == 4 * 5 * 4 and s["labels"] == "soft"
    w2 = torch.tensor([.5, .4, .2, .2, 1., 1.])                        # asymmetric -> counted as directed entries
    s = graph_size(x, ei, w2)
    assert not s["edge_symmetric"] and s["num_edges"] == 6


def test_real_size_and_grid():
    assert COMMON_RATIOS["cora"] == [0.005, 0.01, 0.03] and too_few_nodes() == []
    d = load_dataset("cora", verbose=False)
    s = d.meta["size"]
    assert s["num_edges"] == 5278 and s["feature_bytes"] == 2708 * 1433 * 4 and s["edge_bytes"] == 5278 * 8
    assert s["feature_bytes_sparse"] < s["feature_bytes"]


class SoftDummy(BaseDistiller):
    name = "softdummy"
    def distill_raw(self, data, ratio, seed):
        n = int(ratio * data.num_nodes) + 3                            # achieved != requested on purpose
        idx = data.distill_mask.nonzero(as_tuple=True)[0][:n]
        return data.x[idx], data.y[idx]
    def to_pyg(self, raw, data):
        x, y = raw
        q = torch.nn.functional.one_hot(y, data.num_classes).float() * 0.8 + 0.2 / data.num_classes
        n = x.size(0)
        ei = torch.stack([torch.arange(n), torch.arange(n)])           # self loops only
        return Data(x=x, edge_index=ei, y_soft=q, num_nodes=n)


def test_too_few_nodes_status():
    real = load_dataset("cora", verbose=False)
    out, info = SoftDummy(device="cpu").run(real, 0.0005, seed=0)      # safeguard: int(0.0005*2708)=1 < 7 classes
    assert out is None and info["status"] == "TOO_FEW_NODES" and info["n_syn_requested"] == 1


def test_soft_labels_and_budget_fields():
    real = load_dataset("cora", verbose=False)
    out, info = SoftDummy(device="cpu").run(real, 0.02, seed=0)
    assert info["n_syn_requested"] == 54 and info["n_syn_achieved"] == 57 and info["n_syn_gap"] == 3
    assert out.y_soft.shape == (57, 7) and out.y.shape == (57,)         # soft survives, hard view derived
    assert info["size"]["labels"] == "soft" and info["size"]["label_bytes"] == 57 * 7 * 4
    assert 0 < info["byte_ratio"] < 1
    p = "/tmp/_soft.pt"; torch.save(out, p); out2 = torch.load(p, weights_only=False)
    assert torch.equal(out2.y_soft, out.y_soft)
    r = NodeClassification().run_distilled(out2, real, NCConfig(models=("GCN",), epochs=5, eval_seeds=(0,), device="cpu"))
    assert r["status"] == "ok" and r["soft_labels"] is True


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
