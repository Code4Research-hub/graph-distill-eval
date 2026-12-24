"""python tests/test_cgc.py  (CPU, Cora)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from types import SimpleNamespace
from dataset_loader import load_dataset
from methods import get_method
from methods.cgc import adapter as A, utils as U
from methods.cgc.ratios import NATIVE_N_SYN


def _run(real, r=0.01, seed=0):
    return get_method("cgc")(device="cpu").run(real, r, seed)


def test_budget_shape_and_flags():
    real = load_dataset("cora", verbose=False)
    g, info = _run(real)
    assert info["status"] == "ok" and g.x.size(0) == 27 == int(0.01 * real.num_nodes) and info["n_syn_gap"] == 0
    assert sum(info["class_budget"]) == 27 and torch.bincount(g.y, minlength=7).tolist() == info["class_budget"]
    assert info["hparams_tuned"] is False and info["hparams_source"]["borrowed"] and info["feature_mode"] == "none"
    assert g.feat_norm["mode"] == "none" and g.feat_norm["gcf_hops"] == 0 and not g.edge_directed
    ei = g.edge_index
    assert (ei[0] != ei[1]).all() and set(map(tuple, ei.t().tolist())) == set(map(tuple, ei.flip(0).t().tolist()))
    assert info["propagation_steps_in_get_feature"] == 3 and info["paper_K"] == 2


def test_heldout_labels_never_reach_cgc():
    real = load_dataset("cora", verbose=False)
    r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask
    assert int(h.sum()) > 0
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real); b, _ = _run(r2)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y)


def test_deterministic_and_seed_changes_something():
    real = load_dataset("cora", verbose=False)
    a, _ = _run(real, seed=0); b, _ = _run(real, seed=0); c, _ = _run(real, seed=1)
    assert torch.equal(a.x, b.x) and not torch.equal(a.x, c.x)


def test_hparams_resolution_uses_authors_table():
    from common.isolate import isolated_import
    with isolated_import(A.ORIG, ["scr.para", "scr.utils"], stubs=A.STUBS, attr_stubs=A.ATTR_STUBS) as m:
        para = getattr(m, "scr.para")
        hp, src = U.resolve_hparams("cora", 140, para)
        assert hp == {"adj_T": 0.9, "alpha": 7, "tau": 0.1, "aug_ratio": 0.3} and src["tuned"] and not src["borrowed"]
        hp, src = U.resolve_hparams("cora", 27, para)           # nearest native row: 35 nodes (ratio 0.013), 30 % away -> borrowed
        assert hp["adj_T"] == 0.8 and hp["alpha"] == 1 and src["borrowed"] and not src["tuned"]
        hp, src = U.resolve_hparams("pubmed", 197, para)
        assert hp == {"adj_T": 0.95, "alpha": 3, "tau": 10, "aug_ratio": 0.55} and src["borrowed"] and "defaults" in src["source"]
        hp, src = U.resolve_hparams("ogbn-arxiv", 846, para)    # arxiv 0.005 row = 909 nodes: within 10 %
        assert hp["aug_ratio"] == 3 and src["tuned"]
        # the authors' ratio_transfer: None (-> crash later) for an unlisted ratio on cora, passthrough elsewhere
        ut = getattr(m, "scr.utils")
        assert ut.ratio_transfer(SimpleNamespace(dataset_name="cora", ratio=0.01)) is None
        assert ut.ratio_transfer(SimpleNamespace(dataset_name="pubmed", ratio=0.01)) == 0.01
    assert NATIVE_N_SYN["cora"] == {0.013: 35, 0.026: 70, 0.052: 140}


def test_get_feature_uses_three_propagation_steps():
    from common.isolate import isolated_import
    torch.manual_seed(0)
    n = 8
    a = (torch.rand(n, n) > 0.6).float(); a = ((a + a.t()) > 0).float(); a.fill_diagonal_(0)
    h = torch.randn(n, 5)
    with isolated_import(A.ORIG, ["scr.utils"], stubs=A.STUBS, attr_stubs=A.ATTR_STUBS) as m:
        ut = getattr(m, "scr.utils")
        x = ut.get_feature(a, h, 2.0)
        an, lap = ut.normalize_adj_tensor(a), ut.laplacian_tensor(a)
        def solve(k):
            q = torch.linalg.matrix_power(an, k)
            return torch.linalg.solve(q @ q.t() + lap, 2.0 * q.t() @ h)
        assert torch.allclose(x, solve(3), atol=1e-4) and not torch.allclose(x, solve(2), atol=1e-3)


def test_normalize_adj_self_loop_check_only_looks_at_node_zero():
    from common.isolate import isolated_import
    ei = torch.tensor([[0, 1, 2], [0, 2, 1]])                    # self loop on node 0 only
    d = SimpleNamespace(edge_index=ei, x=torch.zeros(3, 2))
    with isolated_import(A.ORIG, ["scr.utils"], stubs=A.STUBS, attr_stubs=A.ATTR_STUBS) as m:
        adj = getattr(m, "scr.utils").normalize_adj_sparse(d).to_dense()
    assert adj[1, 1] == 0 and adj[2, 2] == 0 and adj[0, 0] > 0      # nodes 1, 2 got no self loop


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
