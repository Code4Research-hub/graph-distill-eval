"""python tests/test_bonsai.py  (CPU, Cora)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dataset_loader import load_dataset
from methods import get_method


def _run(real, r=0.01, seed=0, **kw):
    return get_method("bonsai")(device="cpu", **kw).run(real, r, seed)


def test_budget_search_close_to_n_syn():
    real = load_dataset("cora", verbose=False)
    for r in (0.005, 0.01, 0.03):
        g, info = _run(real, r)
        want = int(r * real.num_nodes)
        assert info["status"] == "ok" and info["n_syn_requested"] == want
        assert abs(g.x.size(0) - want) <= max(2, 0.1 * want), (r, g.x.size(0), want)
        assert g.x.size(0) == info["n_syn_achieved"] and info["budget_mode"] == "nodes"
        assert g.loss_mask.any() and g.feat_norm["cols"].numel() == g.x.size(1) == info["features_used"]
        assert (g.y[~g.loss_mask] == 0).all() and not info["classes_missing"]


def test_heldout_labels_never_reach_bonsai():
    real = load_dataset("cora", verbose=False)
    r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask; assert int(h.sum()) > 0
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real); b, _ = _run(r2)
    assert torch.equal(a.orig_idx, b.orig_idx) and torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index)
    assert not (a.loss_mask & real.heldout_mask[a.orig_idx]).any()


def test_deterministic():
    real = load_dataset("cora", verbose=False)
    a, _ = _run(real); b, _ = _run(real)
    assert torch.equal(a.orig_idx, b.orig_idx) and torch.equal(a.edge_index, b.edge_index)


def test_bytes_mode_is_native_fraction():
    real = load_dataset("cora", verbose=False)
    g, info = _run(real, 0.01, budget="bytes")
    assert info["budget_mode"] == "bytes" and abs(info["target_size_frac"] - 0.01) < 1e-12
    assert g.x.size(0) > 0.05 * real.num_nodes          # 1 % of the dense bytes buys far more than 1 % of the nodes on sparse Cora


def test_features_are_real_rows_and_columns():
    real = load_dataset("cora", verbose=False)
    g, _ = _run(real)
    assert torch.equal(g.x, real.x.float()[g.orig_idx][:, g.feat_norm["cols"]])


def test_shim_matches_dense():
    from methods.bonsai.shim_torch_sparse import make_module
    m = make_module(); n = 6
    r = torch.tensor([0, 1, 2, 3, 4, 5, 1]); c = torch.tensor([1, 2, 3, 4, 5, 0, 0]); v = torch.rand(7)
    A = m.SparseTensor(row=r, col=c, value=v, sparse_sizes=(n, n)); X = torch.randn(n, 4)
    dense = torch.zeros(n, n); dense.index_put_((r, c), v, accumulate=True)
    assert torch.allclose(A @ X, dense @ X, atol=1e-5) and torch.allclose(m.matmul(A, X), dense @ X, atol=1e-5)


def test_memory_guard_predicts_and_records():
    from methods.bonsai import adapter as A
    real = load_dataset("cora", verbose=False)
    g, info = _run(real, 0.01)
    mg = info["memory_guard"]
    assert mg["outcome"] == "fits" and mg["matrix_shape"][0] == mg["matrix_shape"][1] == info["n_train"] and mg["ram_bytes"] > mg["matrix_bytes_estimate"]
    old = A.total_ram_bytes
    A.total_ram_bytes = lambda: 1000                       # pretend the machine has 1 kB
    try:
        g, info = _run(real, 0.01)
        assert g is None and info["status"] == "OOM" and info["oom_type"] == "PredictedMemoryError" and "PREDICTED" in info["oom_message"]
        g, info = _run(real, 0.01, rknn_sample_frac=0.0001)   # 1 x n matrix of ~8.7 kB: still more than 1 kB
        assert info["oom_type"] == "PredictedMemoryError"
    finally:
        A.total_ram_bytes = old
    g, info = _run(real, 0.01, rknn_sample_frac=0.3)
    assert info["status"] == "ok" and info["memory_guard"]["matrix_shape"][0] == int(0.3 * info["n_train"])


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=3)
    sys.exit(bad)
