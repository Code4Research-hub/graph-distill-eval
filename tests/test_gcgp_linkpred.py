"""python tests/test_gcgp_linkpred.py  (CPU, Cora, few epochs)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch_geometric.data import Data
from common.edges import make_edge_split, train_graph_edges, gcf
from dataset_loader import load_dataset
from downstream.base import EvalError
from downstream.linkpred.task import LinkPrediction, LinkPredConfig, edge_targets, sample_negatives

CFG = LinkPredConfig(eval_seeds=(0,), epochs=20, eval_every=10, hidden=16, out=8, device="cpu")


def _pairs(ei, n):
    return set((ei[0].long() * n + ei[1].long()).tolist())


def test_edge_split():
    real = load_dataset("cora", verbose=False)
    n = real.num_nodes
    a = make_edge_split(real.edge_index, n, seed=0)
    b = make_edge_split(real.edge_index, n, seed=0)
    c = make_edge_split(real.edge_index, n, seed=1)
    assert a["hash"] == b["hash"] and a["hash"] != c["hash"]
    allp = _pairs(torch.cat([a["train_pos"], a["val_pos"], a["test_pos"]], 1), n)
    assert len(allp) == real.meta["num_edges"] == a["train_pos"].size(1) + a["val_pos"].size(1) + a["test_pos"].size(1)
    tr, va, te = (_pairs(a[k], n) for k in ("train_pos", "val_pos", "test_pos"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert abs(len(va) / len(allp) - 0.05) < 0.002 and abs(len(te) / len(allp) - 0.10) < 0.002
    vn, tn = _pairs(a["val_neg"], n), _pairs(a["test_neg"], n)
    assert not (vn & allp) and not (tn & allp) and not (vn & tn) and len(vn) == len(va) and len(tn) == len(te)


def test_loader_removes_lp_edges():
    full = load_dataset("cora", verbose=False)
    rm = load_dataset("cora", verbose=False, lp_remove_edges=True)
    sp = rm.edge_split
    assert rm.meta["lp_edges_removed"] and rm.meta["edge_split_hash"] == sp["hash"] and not full.meta["lp_edges_removed"]
    n = full.num_nodes
    held = _pairs(torch.cat([sp["val_pos"], sp["test_pos"]], 1), n)
    assert not (_pairs(rm.edge_index[:, rm.edge_index[0] < rm.edge_index[1]], n) & held)
    assert rm.edge_index.size(1) == 2 * sp["train_pos"].size(1) and torch.equal(rm.edge_index_full, full.edge_index)


def test_gcf_matches_original_filter():
    from methods.gcgp import adapter as A
    real = load_dataset("cora", verbose=False)
    hp = {"K": 2, "batch": 5000, "num_hops": 1}
    with A.isolated_import(A.OGB, ["gpr", "sgnk", "OgbLoader", "utils"], stubs=A.STUBS) as m:
        L = A.make_loader(m, real, hp, torch.device("cpu"))
        feats = L.features.clone()
        assert L.n_train == int(real.distill_mask.sum())
        mean, std = A.feature_stats(real.x.float())
        assert torch.allclose(L.normalize_data(real.x.float()), (real.x.float() - mean) / std, atol=1e-5)
    mine = gcf((real.x.float() - mean) / std, real.edge_index, 2)
    assert torch.allclose(feats, mine, atol=1e-4), (feats - mine).abs().max()


def test_gcgp_graph_filter_gives_alpha_a_gradient_and_edges_come_from_alpha():
    from methods import get_method
    gpr = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "methods/gcgp/original/gcgp_ogb/gpr.py")).read()
    assert any(l.strip() == "G_s = self.GCF(A_s, G_s, self.K)" for l in gpr.splitlines())   # active, not commented out
    real = load_dataset("cora", verbose=False)
    out, info = get_method("gcgp")(device="cpu", hparams={"epochs": 3}).run(real, 0.01, 0)
    assert info["status"] == "ok" and out.x.size(0) == 27 == info["n_syn_achieved"]
    assert info["alpha_grad_first_step"] > 0                              # structure is actually being learned
    g = info["graph"]
    assert g["directed_edges"] == out.edge_index.size(1) == g["edges_in_graph"] and out.edge_index[0].ne(out.edge_index[1]).all()
    assert g["undirected_pairs_after_or"] >= g["directed_edges"] // 2 and g["density_after_or"] >= g["directed_density"] / 2
    assert out.edge_directed and out.feat_norm["gcf_hops"] == 0
    # orientation: A[i,j]=1 means i aggregates from j, so the PyG edge (source j -> target i) is [j; i]
    A = torch.tensor([[1., 1, 0], [0, 1, 0], [0, 0, 1]])
    from methods.gcgp.utils import adjacency_to_graph
    assert adjacency_to_graph(A)[0].tolist() == [[1], [0]] and adjacency_to_graph(A, orientation="authors_script")[0].tolist() == [[0], [1]]
    # size accounting counts the directed entries of an asymmetric edge set (not the OR pairs)
    assert out.meta["size"]["edge_symmetric"] is False and out.meta["size"]["num_edges"] == g["directed_edges"]
    o2, i2 = get_method("gcgp")(device="cpu", hparams={"epochs": 3}, symmetrize=True, eval_gcf_hops=3).run(real, 0.01, 0)
    assert i2["graph"]["edges_in_graph"] == 2 * g["undirected_pairs_after_or"] and o2.feat_norm["gcf_hops"] == 3
    assert o2.meta["size"]["edge_symmetric"] is True and o2.meta["size"]["num_edges"] == g["undirected_pairs_after_or"]
    assert abs(out.y_soft.sum(1) - 1).max() < 1e-5 and True
    assert info["hparams_tuned"] is False and "reciprocal_pairs" in g and info["lp_edges_removed"] is False


def _dist(real, ei, ew=None, normalized=False, removed=False, h=None):
    n = max(int(ei.max()) + 1 if ei.numel() else 0, 12)
    g = Data(x=torch.randn(n, real.x.size(1)), y=torch.arange(n) % 7, edge_index=ei, num_nodes=n)
    if ew is not None:
        g.edge_weight = ew
    g.edge_weight_is_normalized = normalized
    g.feat_norm = {"mode": "row"}
    g.meta = dict(method="t", ratio=0.01, seed=0, lp_edges_removed=removed, edge_split_hash=h)
    return g


def test_linkpred_statuses_and_leak_flags():
    real = load_dataset("cora", verbose=False)
    lp = LinkPrediction()
    r = lp.run_full(real, CFG)
    assert r["status"] == "ok" and 0.4 < r["scores"]["auc_mean"] <= 1 and r["leaky"] is False and "ap_mean" in r["scores"]
    n = 12
    A = torch.rand(n, n); A = (A + A.T) / 2; A.fill_diagonal_(0); A = A - 0.5                  # dense, weights of both signs
    ei = (A != 0).nonzero(as_tuple=False).T
    r = lp.run_distilled(_dist(real, ei, A[ei[0], ei[1]]), real, CFG)
    assert r["status"] == "ok" and r["leaky"] is True and r["train_graph"]["weighted"]
    r = lp.run_distilled(_dist(real, torch.tensor([[0, 1], [1, 0]]), removed=True, h=None), real, CFG)
    assert r["status"] == "ok" and r["leaky"] is False
    empty = _dist(real, torch.empty(2, 0, dtype=torch.long)); empty.num_nodes = 12
    assert lp.run_distilled(empty, real, CFG)["status"] == "NO_TRAIN_EDGES"
    full = (torch.ones(n, n) - torch.eye(n)).nonzero(as_tuple=False).T
    assert lp.run_distilled(_dist(real, full), real, CFG)["status"] == "NO_NEGATIVES"
    try:
        lp.run_distilled(_dist(real, torch.tensor([[0, 1], [1, 0]]), h="deadbeef"), real, CFG); raise AssertionError
    except EvalError:
        pass


def test_negatives_never_positive():
    n = 30
    ei = torch.randint(0, n, (2, 100)); ei = ei[:, ei[0] != ei[1]]
    pos, t, code = edge_targets(ei, None, n)
    neg = sample_negatives(pos.size(1), n, code, torch.Generator().manual_seed(0))
    assert not (_pairs(neg, n) & set(code.tolist())) and (neg[0] != neg[1]).all()


def test_no_leak_real_graph_encoded_with_train_edges(monkeypatch=None):
    # the evaluation graph is train edges only: test edges must be absent from the message-passing graph
    real = load_dataset("cora", verbose=False)
    sp = make_edge_split(real.edge_index, real.num_nodes)
    tr = _pairs(train_graph_edges(sp), real.num_nodes)
    te = _pairs(torch.cat([sp["test_pos"], sp["test_pos"].flip(0)], 1), real.num_nodes)
    assert not (tr & te)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
