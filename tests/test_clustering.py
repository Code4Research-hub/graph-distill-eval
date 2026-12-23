"""python tests/test_clustering.py  (CPU, Cora, few epochs)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from torch_geometric.data import Data
from dataset_loader import load_dataset
from common.features import apply_feature_norm
from downstream.base import EvalError
from downstream.clustering import adapter
from downstream.clustering.metrics import cluster_metrics, modularity
from downstream.clustering.task import NodeClustering, ClusteringConfig

CFG = ClusteringConfig(eval_seeds=(0, 1), epochs_p1=3, epochs_p2=3, overrides=dict(hidden_dim=64), device="cpu")


def test_metrics_match_original_evaluation():
    rng = np.random.RandomState(0)
    yt = rng.randint(0, 5, 400); yp = np.where(rng.rand(400) < 0.6, yt, rng.randint(0, 5, 400))
    with adapter.load_original() as o:
        import importlib
        ev = importlib.import_module("diffclus.evaluate")
        acc, _ = ev.cluster_acc(yt.copy(), yp.copy())
    r = cluster_metrics(yt, yp)
    assert abs(r["acc"] - acc) < 1e-9


def test_modularity():
    ei = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])
    assert abs(modularity(ei, torch.tensor([0, 0, 0, 1, 1, 1]), 6) - 0.5) < 1e-9
    assert modularity(ei, torch.zeros(6, dtype=torch.long), 6) < 1e-9


def test_training_identical_to_original_when_unweighted():
    real = load_dataset("cora", verbose=False)
    x = apply_feature_norm(real.x, {"mode": "row"}).float(); ei = real.edge_index; n = x.size(0)
    with adapter.load_original() as o:
        hp = dict(o.hpo["cora"]); hp["hidden_dim"] = 32
        cand_o = o.pool.build_exact_pool(x, ei, n, "cpu", alpha=hp["ppr_alpha"], k_hops=hp["ppr_hops"], knn_k=hp["knn_k"])
        cand, info = adapter.build_pool(o, x, ei, None, n, "cpu", hp, "exact", False)
        assert torch.equal(cand, cand_o) and not info["knn_k_capped"]
        d = Data(x=x, edge_index=ei); d.num_classes = 7
        emb_o = o.train.train_diffclus(d, cand_o, 0, hp["hidden_dim"], 2, hp["lr_p1"], hp["lr_p2"], hp["momentum"], hp["temp"],
                                       hp["coassign_floor_mult"], hp["neighbor_weight"], 4, 4,
                                       hp["drop_edge_p_1"], hp["drop_feat_p_1"], hp["drop_edge_p_2"], hp["drop_feat_p_2"], "cpu")
        W = adapter.make_model_class(o)
        model, _ = adapter.train_model(o, W, x, ei, None, cand, 7, 0, hp, 4, 4, 2, "cpu")
        emb = model.embed(x, ei)
        # Phase 2 uses index_add_/sparse ops that are not bit-reproducible on multithreaded CPU even in the ORIGINAL (two runs of
        # the original differ by ~1e-3 after 4 steps), so compare Phase 1 exactly and the full pipeline at that noise level.
        e1o = o.train.train_diffclus(d, cand_o, 0, hp["hidden_dim"], 2, hp["lr_p1"], hp["lr_p2"], hp["momentum"], hp["temp"],
                                     hp["coassign_floor_mult"], hp["neighbor_weight"], 4, 0,
                                     hp["drop_edge_p_1"], hp["drop_feat_p_1"], hp["drop_edge_p_2"], hp["drop_feat_p_2"], "cpu")
        m1, _ = adapter.train_model(o, W, x, ei, None, cand, 7, 0, hp, 4, 0, 2, "cpu")
        assert torch.equal(m1.embed(x, ei), e1o)
    assert torch.allclose(emb, emb_o, atol=1e-3), (emb - emb_o).abs().max()


def test_full_and_distilled_weighted():
    real = load_dataset("cora", verbose=False)
    nc = NodeClustering()
    r = nc.run_full(real, CFG)
    assert r["status"] == "ok" and 0 <= r["scores"]["acc_mean"] <= 1 and r["config_tuned"] is False  # overrides given
    assert "scores_centre" in r and r["pool_info"]["pool"] == "exact"
    n = 30                                                           # GDEM-like: dense, normalized, weighted
    A = torch.rand(n, n); A = (A + A.T) / 2; A = A / A.sum(1, keepdim=True)
    ei = A.nonzero(as_tuple=False).T
    g = Data(x=torch.randn(n, real.x.size(1)), y=torch.randint(0, 7, (n,)), edge_index=ei,
             edge_weight=A[ei[0], ei[1]] - 0.01, num_nodes=n)          # a few negative weights
    g.edge_weight_is_normalized = True; g.node_mode = real.node_mode; g.feat_norm = {"mode": "row"}
    g.meta = dict(method="gdem", ratio=0.01, seed=0, heldout_hash=real.meta["heldout_hash"])
    r = nc.run_distilled(g, real, CFG)
    assert r["status"] == "ok" and r["num_scored"] == 542 and r["weights_normalized"] and "neg_weight_frac" in r
    assert "modularity_mean" in r["scores"] and "acc_mean" in r["scores_centre"]


def test_tiny_graph_knn_cap():
    real = load_dataset("cora", verbose=False)                       # Cora 0.5% = 13 nodes, tuned knn_k = 20
    n = 13
    g = Data(x=torch.rand(n, real.x.size(1)), y=torch.randint(0, 7, (n,)), edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
             num_nodes=n)
    g.node_mode = real.node_mode; g.feat_norm = {"mode": "row"}
    g.meta = dict(method="x", ratio=0.005, seed=0, heldout_hash=real.meta["heldout_hash"])
    r = NodeClustering().run_distilled(g, real, CFG)
    assert r["status"] == "ok" and r["pool_info"]["knn_k_capped"] and r["pool_info"]["knn_k_effective"] == 12
    g.x, g.y = g.x[:5], g.y[:5]
    try: NodeClustering().run_distilled(g, real, CFG); raise AssertionError
    except (EvalError, AssertionError) as e: assert "clusters" in str(e)


def test_all_mode_refused():
    real = load_dataset("cora", node_mode="all", verbose=False)
    try: NodeClustering().run_full(real, CFG)
    except EvalError: return
    raise AssertionError


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
