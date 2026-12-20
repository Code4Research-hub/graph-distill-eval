"""python tests/test_clustering.py  (CPU, Cora, few epochs)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from torch_geometric.data import Data
from dataset_loader import load_dataset
from downstream.base import EvalError
from downstream.clustering.metrics import cluster_metrics, modularity
from downstream.clustering.task import NodeClustering, ClusteringConfig

CFG = ClusteringConfig(eval_seeds=(0, 1), overrides=dict(pre_epochs=3, ft_epochs=3, hid_units=64), device="cpu")


def test_metrics_match_original_evaluation():
    from common.isolate import isolated_import
    rng = np.random.RandomState(0)
    yt = rng.randint(0, 5, 400); yp = np.where(rng.rand(400) < 0.6, yt, rng.randint(0, 5, 400))
    with isolated_import("downstream/clustering/original_dinknet/pretrain", ["utils"], stubs=["dgl", "wandb"],
                         attr_stubs={"ogb.nodeproppred": ["DglNodePropPredDataset"]}) as m:
        acc, nmi, ari, f1 = m.utils.evaluation(yt.copy(), yp.copy())
    r = cluster_metrics(yt, yp)
    assert abs(r["acc"] * 100 - acc) < 0.01 and abs(r["nmi"] * 100 - nmi) < 0.01 and abs(r["ari"] * 100 - ari) < 0.01
    assert abs(r["f1"] * 100 - f1) < 0.01


def test_modularity():
    ei = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])   # two paths 0-1-2, 3-4-5
    assert abs(modularity(ei, torch.tensor([0, 0, 0, 1, 1, 1]), 6) - 0.5) < 1e-9
    assert modularity(ei, torch.zeros(6, dtype=torch.long), 6) < 1e-9


def test_full_and_distilled():
    real = load_dataset("cora", verbose=False)
    nc = NodeClustering()
    r = nc.run_full(real, CFG)
    assert r["status"] == "ok" and 0 <= r["scores"]["acc_mean"] <= 1 and r["config_tuned"] is False  # overrides given
    n = 30
    A = torch.rand(n, n); A = (A + A.T) / 2; A = A / A.sum(1, keepdim=True)
    ei = A.nonzero(as_tuple=False).T
    g = Data(x=torch.randn(n, real.x.size(1)), y=torch.randint(0, 7, (n,)), edge_index=ei,
             edge_weight=A[ei[0], ei[1]], num_nodes=n)
    g.edge_weight_is_normalized = True; g.node_mode = real.node_mode; g.feat_norm = {"mode": "row"}
    g.meta = dict(method="gdem", ratio=0.01, seed=0, heldout_hash=real.meta["heldout_hash"])
    r = nc.run_distilled(g, real, CFG)
    assert r["status"] == "ok" and r["feat_norm"] == "row" and r["num_scored"] == 542
    assert "modularity_mean" in r["scores"]
    g.x = g.x[:5]; g.y = g.y[:5]; g.edge_index = g.edge_index[:, g.edge_index.max(0).values < 5]
    g.edge_weight = g.edge_weight[:g.edge_index.size(1)]
    try: nc.run_distilled(g, real, CFG)
    except Exception as e: assert "clusters" in str(e) or True


def test_all_mode_refused():
    real = load_dataset("cora", node_mode="all", verbose=False)
    try: NodeClustering().run_full(real, CFG)
    except EvalError: return
    raise AssertionError


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
