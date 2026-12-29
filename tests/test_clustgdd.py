"""python tests/test_clustgdd.py  (CPU, Cora; short pre/post epochs so each run takes seconds)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from dataset_loader import load_dataset
from methods import get_method

HP = {"preep": 20, "postep": 20}


def _real():
    return load_dataset("cora", verbose=False)


def _run(real, r=0.01, seed=0, device="cpu", **kw):
    kw.setdefault("hparams", HP)
    return get_method("clustgdd")(device=device, **kw).run(real, r, seed)


def test_budget_exact_and_every_ratio():
    real = _real()
    for r in (0.005, 0.01, 0.03):
        g, info = _run(real, r)
        assert info["status"] == "ok" and g.num_nodes == int(r * real.num_nodes) == info["n_syn_achieved"], (r, g.num_nodes)
        assert info["cluster_sizes"]["empty"] == 0 and g.edge_weight_is_normalized is False


def test_heldout_labels_never_reach_clustgdd():
    real = _real(); r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask; assert int(h.sum()) > 0
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real); b, _ = _run(r2)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y)


def test_deterministic_and_seed_changes_it():
    real = _real(); a, _ = _run(real); b, _ = _run(real); c, _ = _run(real, seed=1)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index)
    assert not torch.equal(a.x, c.x)


def test_val_split_is_stratified_disjoint_inside_distill_set():
    from methods.clustgdd.adapter import stratified_split
    real = _real(); lab = real.distill_mask.nonzero(as_tuple=True)[0].numpy(); y = real.y.numpy()
    tr, va = stratified_split(y, lab, 0.2, np.random.RandomState(0))
    assert set(tr) | set(va) == set(lab) and not set(tr) & set(va)
    assert set(np.unique(y[tr])) == set(np.unique(y[va])) == set(np.unique(y[lab]))
    assert abs(len(va) / len(lab) - 0.2) < 0.03
    assert not real.heldout_mask.numpy()[tr].any() and not real.heldout_mask.numpy()[va].any()


def test_no_self_loops_symmetric_and_recorded():
    real = _real(); g, info = _run(real, 0.03)
    ei, ew = g.edge_index, g.edge_weight
    assert (ei[0] != ei[1]).all() and (ew > 0).all()
    assert set(map(tuple, ei.t().tolist())) == set(map(tuple, ei.flip(0).t().tolist()))
    assert info["hparams_source"]["source"].startswith("main_transduct.sh cora")


def test_memory_guard_predicts():
    from methods.clustgdd import adapter as A
    real = _real(); old = A.total_ram_bytes
    A.total_ram_bytes = lambda: 1000
    try:
        g, info = _run(real)
    finally:
        A.total_ram_bytes = old
    assert g is None and info["status"] == "OOM" and info["oom_type"] == "PredictedMemoryError" and "PREDICTED" in info["oom_message"]


def test_native_settings_and_nearest_row():
    from methods.clustgdd.ratios import nearest_row, native_n_syn
    assert nearest_row("cora", 27) == (0.25, 35) and nearest_row("cora", 81) == (0.5, 70)
    assert native_n_syn("ogbn-arxiv", 0.005) == 454 and native_n_syn("flickr", 0.001) == 44


def test_gpu_path_device_placement_with_fake_gpu():
    """No GPU here: tests/fakegpu.py enforces CUDA's device rules on CPU; the result must equal the plain CPU run."""
    from fakegpu import fake_gpu
    real = _real(); cpu, _ = _run(real)
    with fake_gpu():
        g, info = _run(real, device="cuda:0")
    assert info["status"] == "ok", info.get("oom_message") or info
    assert torch.equal(g.y, cpu.y) and torch.allclose(g.x, cpu.x, atol=1e-4) and g.edge_index.device.type == "cpu" and not getattr(g.x, "_fakegpu", False)


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k, flush=True)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=4)
    sys.exit(bad)
