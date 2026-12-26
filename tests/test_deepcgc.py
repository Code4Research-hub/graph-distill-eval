"""python tests/test_deepcgc.py  (CPU, Cora)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dataset_loader import load_dataset
from methods import get_method
from methods.base import MethodConfigError
from methods.deepcgc import adapter as A, utils as U
from methods.deepcgc.ratios import NATIVE, NATIVE_N_SYN
from common.isolate import isolated_import, load_script_defs

OVR = {"ot_epochs": 12, "warmup": 4, "update_iter": 2}               # short runs; the real settings are exercised by the examples in the docs


def _run(real, r=0.01, seed=0, **kw):
    return get_method("deepcgc")(device="cpu", **kw).run(real, r, seed)


def test_budget_shape_flags_and_selfloops_dropped():
    real = load_dataset("cora", verbose=False)
    g, info = _run(real, hparams=OVR)
    assert info["status"] == "ok" and g.x.size(0) == 27 == int(0.01 * real.num_nodes) and info["n_syn_gap"] == 0
    assert sum(info["class_budget"]) == 27 and torch.bincount(g.y, minlength=7).tolist() == info["class_budget"]
    assert info["hparams_tuned"] is False and info["feature_mode"] == "none" and g.feat_norm["gcf_hops"] == 0
    ei = g.edge_index
    assert (ei[0] != ei[1]).all()                                    # the authors' diagonal is dropped
    assert info["graph"]["self_loops_in_original_output"] == 27 and info["self_loops_dropped"] == 27
    assert info["propagation_steps_in_get_feature"] == 3 and info["paper_K"] == 2 and not g.edge_directed
    assert info["ot_refreshes"] >= 1 and info["empty_clusters"] == 0


def test_heldout_labels_never_reach_deepcgc():
    real = load_dataset("cora", verbose=False)
    r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real, hparams=OVR); b, _ = _run(r2, hparams=OVR)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y)


def test_deterministic_and_seed_changes_something():
    real = load_dataset("cora", verbose=False)
    a, _ = _run(real, seed=0, hparams=OVR); b, _ = _run(real, seed=0, hparams=OVR); c, _ = _run(real, seed=1, hparams=OVR)
    assert torch.equal(a.x, b.x) and not torch.equal(a.x, c.x)


def test_hparams_resolution_reads_the_authors_yaml():
    cfg = A.ORIG / "config"
    with isolated_import(A.ORIG, A.NAMES, stubs=A.STUBS, attr_stubs=A.ATTR_STUBS):
        defs = load_script_defs(A.ORIG / "main.py", "args = parser.parse_args()")
        d = U.parser_defaults(defs)
    assert d["adj_T"] == 0.95 and d["epsilon"] == 0.2 and d["delta"] == 10 and d["sigma"] == 0.5 and d["noise_level"] == 0.1
    hp, src = U.resolve_hparams("cora", 70, cfg, d)
    assert hp["adj_T"] == 0.99 and hp["epsilon"] == 0.05 and hp["ot_epochs"] == 60 and src["tuned"] and not src["borrowed"]
    hp, src = U.resolve_hparams("cora", 27, cfg, d)                  # nearest native row: 35 nodes (ratio 0.013), 30 % away -> borrowed
    assert hp["adj_T"] == 0.95 and hp["update_iter"] == 4 and src["borrowed"] and not src["tuned"] and src["native_ratio_row"] == 0.013
    hp, src = U.resolve_hparams("pubmed", 197, cfg, d)
    assert hp == d and src["borrowed"] and "defaults" in src["source"]
    hp, src = U.resolve_hparams("ogbn-products", 1000, cfg, d)       # the repo ships no yaml for products
    assert hp == d and not src["tuned"]
    hp, src = U.resolve_hparams("cora", 70, cfg, d, {"adj_T": 0.5})
    assert hp["adj_T"] == 0.5 and not src["tuned"] and src["overridden"] == ["adj_T"]
    for ds, rows in NATIVE.items():                                   # our native-size table matches the yaml blocks exactly
        assert set(U.yaml_rows(cfg, ds)) == set(rows), ds


def test_exit0_in_gen_label_is_reported_not_swallowed():
    real = load_dataset("cora", verbose=False)
    g, info = _run(real, hparams={"ot_epochs": 8, "warmup": 2, "update_iter": 1, "epsilon": 1e-9})   # tiny epsilon -> exp overflow -> NaN plan
    assert g is None and info["status"] == "NO_CONFIG" and "exit(0)" in info["error"]
    g, info = _run(real, hparams=OVR)
    assert info["status"] == "ok"                                     # and the process was not terminated


def test_get_adj_keeps_diagonal_and_get_feature_uses_three_steps():
    torch.manual_seed(0)
    n = 8
    a = (torch.rand(n, n) > 0.6).float(); a = ((a + a.t()) > 0).float(); a.fill_diagonal_(0)
    h = torch.randn(n, 5)
    with isolated_import(A.ORIG, ["scr.utils"], stubs=A.STUBS, attr_stubs=A.ATTR_STUBS) as m:
        ut = getattr(m, "scr.utils")
        assert torch.equal(torch.diag(ut.get_adj(h, 0.9)), torch.ones(n))
        x = ut.get_feature(a, h, 2.0)
        an, lap = ut.normalize_adj_tensor(a), ut.laplacian_tensor(a)
        def solve(k):
            q = torch.linalg.matrix_power(an, k)
            return torch.linalg.solve(q @ q.t() + lap, 2.0 * q.t() @ h)
        assert torch.allclose(x, solve(3), atol=1e-4) and not torch.allclose(x, solve(2), atol=1e-3)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
