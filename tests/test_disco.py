"""python tests/test_disco.py  (CPU; Cora with its first 40 feature columns so the 500 hard-coded edge-predictor epochs take seconds)"""
import copy, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dataset_loader import load_dataset
from methods import get_method

HP = {"condensing_loop": 30, "teacher_model_loop": 30}
_CACHE = tempfile.mkdtemp(prefix="disco_test_")


def _real():
    real = load_dataset("cora", verbose=False)
    real = copy.copy(real); real.x = real.x[:, :40].clone()
    return real


def _run(real, r=0.02, seed=0, **kw):
    kw.setdefault("cache_dir", _CACHE); kw.setdefault("hparams", HP); kw.setdefault("threshold", 0.95)
    return get_method("disco")(device="cpu", **kw).run(real, r, seed)


def test_budget_and_class_rule():
    from methods.disco.adapter import class_budget, choose_rate
    real = _real(); g, info = _run(real, 0.02)
    assert info["status"] == "ok" and info["n_syn_requested"] == int(0.02 * real.num_nodes) == 54
    assert abs(g.num_nodes - 54) <= 3 and g.num_nodes == info["n_syn_achieved"] == sum(info["class_budget"].values())
    assert torch.bincount(g.y, minlength=7).tolist() == [info["class_budget"][c] for c in range(7)]
    counts = {c: int(v) for c, v in enumerate(torch.bincount(real.y[real.distill_mask]))}
    assert info["class_budget"] == class_budget(counts, info["reduction_rate_used"])
    for n_syn in (13, 27, 81, 500):                                   # closest reachable total, monotone step function
        rate, tot = choose_rate(counts, n_syn)
        assert abs(tot - n_syn) <= min(abs(sum(class_budget(counts, x).values()) - n_syn) for x in (rate * 0.999, rate * 1.001, rate)) + 8
    assert info["memory_guard"]["outcome"] == "fits" and info["threshold"] == 0.95 and info["feature_mode"] == "row"


def test_heldout_labels_never_reach_disco():
    real = _real(); r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask; assert int(h.sum()) > 0
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real); b, _ = _run(r2)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y)


def test_cache_does_not_change_the_result_and_keys_differ():
    real = _real()
    a, ia = _run(real, 0.02, cache_dir=tempfile.mkdtemp(prefix="disco_fresh_"))          # nothing cached
    b, ib = _run(real, 0.02)                                                              # predictor/teacher/features may be cached already
    b2, ib2 = _run(real, 0.02)
    assert ib2["cache_hit"] == {"edge_predictor": True, "teacher": True, "features": True}
    assert torch.equal(b.x, b2.x) and torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index)   # RNG re-seeded per stage
    c, ic = _run(real, 0.03)                                                              # another ratio: reuses predictor + teacher
    assert ic["cache_hit"]["edge_predictor"] and ic["cache_hit"]["teacher"] and not ic["cache_hit"]["features"] and ic["cache_root"] == ib["cache_root"]
    r2 = copy.copy(real); r2.edge_index = real.edge_index[:, : real.edge_index.size(1) // 2]   # other REAL edges (e.g. --lp-remove-edges)
    _, i2 = _run(r2, 0.02)
    assert i2["cache_root"] != ib["cache_root"] and not i2["cache_hit"]["edge_predictor"]
    m3 = copy.copy(real); m3.distill_mask = real.distill_mask.clone(); m3.distill_mask[:5] = False
    m3.meta = {**real.meta, "distill_hash": "other"}
    _, i3 = _run(m3, 0.02)
    assert i3["cache_root"] != ib["cache_root"]
    _, i4 = _run(real, 0.02, seed=1)
    assert i4["cache_root"] != ib["cache_root"]
    _, i5 = _run(real, 0.02, threshold=0.99)                                              # threshold only affects the last stage: same cache
    assert i5["cache_root"] == ib["cache_root"] and i5["cache_hit"]["edge_predictor"]


def test_max_aggregator_matches_pyg():
    from methods.disco.glue import MaxAggregator, SparseAdj
    from torch_geometric.utils import scatter
    torch.manual_seed(0)
    n, d, e = 50, 7, 300
    src, dst = torch.randint(0, 40, (e,)), torch.randint(0, 40, (e,))           # nodes 40..49 have no edges at all
    x = torch.randn(n, d)
    adj = SparseAdj(row=src, col=dst, value=torch.ones(e), sparse_sizes=(n, n)).t().cuda()   # the original's construction: after .t(), row = target
    out = MaxAggregator("max").propagate(adj, x=x)
    ref = scatter(x[src], dst, dim=0, dim_size=n, reduce="max")                  # messages flow src -> dst; empty -> 0
    assert torch.allclose(out, ref) and (out[40:] == 0).all()
    import methods.disco.glue as G
    big = G.MaxAggregator().propagate(SparseAdj(torch.randint(0, 5, (3000,)), torch.randint(0, 5, (3000,)), None, (5, 5)), x=torch.randn(5, 3))
    assert big.shape == (5, 3)


def test_feature_modes_roundtrip():
    from common.features import fit_feature_norm, apply_feature_norm
    from methods.disco.ratios import feature_mode
    assert feature_mode("ogbn-arxiv") == "row_standard" and feature_mode("cora") == "row" and feature_mode("reddit") == "row"
    x = torch.rand(100, 6) * (torch.rand(100, 6) > 0.5); m = torch.zeros(100, dtype=torch.bool); m[:60] = True
    info = fit_feature_norm(x, "row_standard", m)
    out = apply_feature_norm(x, info)
    row = apply_feature_norm(x, {"mode": "row"})
    assert torch.allclose(out[m].mean(0), torch.zeros(6), atol=1e-5) and torch.allclose(out, (row - row[m].mean(0)) / row[m].std(0, unbiased=False).clamp(min=1e-12), atol=1e-4)


def test_memory_guard_predicts():
    from methods.disco import adapter as A
    real = _real(); old = A.total_ram_bytes
    A.total_ram_bytes = lambda: 1000
    try:
        g, info = _run(real, 0.02)
    finally:
        A.total_ram_bytes = old
    assert g is None and info["status"] == "OOM" and info["oom_type"] == "PredictedMemoryError" and "PREDICTED" in info["oom_message"]


def test_no_self_loops_symmetric_weights():
    real = _real(); g, info = _run(real, 0.03, threshold=0.9)
    ei, ew = g.edge_index, g.edge_weight
    assert (ei[0] != ei[1]).all() and info["self_loops_dropped"] == g.num_nodes
    assert set(map(tuple, ei.t().tolist())) == set(map(tuple, ei.flip(0).t().tolist())) and (ew >= 0.9).all() and not g.edge_weight_is_normalized


def test_default_threshold_is_099_and_recorded():
    real = _real(); g, info = _run(real, 0.02, threshold=None)
    assert info["threshold"] == 0.99 and info["threshold_departs_from_transductive_script"] is True and info["script_default_threshold"] == 1.0
    assert "DEPARTS" in info["threshold_source"]
    _, i1 = _run(real, 0.02, threshold=1.0)
    assert i1["threshold"] == 1.0 and i1["threshold_departs_from_transductive_script"] is False


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k, flush=True)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=4)
    sys.exit(bad)
