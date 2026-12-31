"""python tests/test_gcond.py  (CPU, Cora, 1-2 training epochs so each run takes seconds)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from dataset_loader import load_dataset
from methods import get_method

HP = {"epochs": 1}


def _run(real, r=0.01, seed=0, device="cpu", **kw):
    kw.setdefault("hparams", HP)
    return get_method("gcond")(device=device, **kw).run(real, r, seed)


def test_sampler_matches_pyg_semantics():
    from methods.gcond.glue import NeighborSampler, SparseTensor, gcond_environment
    with gcond_environment():
        _sampler_checks(NeighborSampler, SparseTensor)


def _sampler_checks(NeighborSampler, SparseTensor):
    torch.manual_seed(0)
    n = 60
    A = (torch.rand(n, n) < 0.15).float() * torch.rand(n, n); A.fill_diagonal_(0)
    r, c = A.nonzero(as_tuple=True)
    adj = SparseTensor(row=r, col=c, value=A[r, c], sparse_sizes=(n, n)).t()          # GCond passes adj.t(); the sampler takes .t() again -> rows of A
    s = NeighborSampler(adj, node_idx=torch.arange(n), sizes=[4, 3], batch_size=8, num_nodes=n)
    batch = np.array([3, 17, 40, 41, 9])
    bs, n_id, adjs = s.sample(batch)
    assert bs == 5 and torch.equal(n_id[:5], torch.as_tensor(batch)) and len(adjs) == 2
    for (adj_t, e, size), k in zip(adjs[::-1], (4, 3)):
        assert size == (adj_t.sparse_sizes()[1], adj_t.sparse_sizes()[0])
    a1 = adjs[-1][0]                                                                   # layer closest to the batch: targets = batch
    row, col, val = a1.coo()
    assert a1.sparse_sizes()[0] == 5
    for i, node in enumerate(batch):
        m = row == i
        cols_global = n_id[col[m]]
        deg = int((A[node] != 0).sum())
        assert m.sum() == min(deg, 4) and len(set(cols_global.tolist())) == int(m.sum())
        assert torch.allclose(val[m], A[node, cols_global])                             # real adjacency values, no re-scaling
    a2 = adjs[0][0]                                                                    # outer layer: targets = n_id of layer 1
    assert a2.sparse_sizes()[0] == a1.sparse_sizes()[1]


def test_budget_exact_and_class_rule():
    real = load_dataset("cora", verbose=False)
    for r in (0.005, 0.01, 0.03):
        g, info = _run(real, r)
        assert info["status"] == "ok" and g.num_nodes == int(r * real.num_nodes) == info["n_syn_achieved"]
        assert sum(info["class_budget"].values()) == g.num_nodes and g.edge_weight_is_normalized is False
        assert torch.bincount(g.y, minlength=7).tolist() == [info["class_budget"][c] for c in range(7)]


def test_heldout_labels_never_reach_gcond():
    real = load_dataset("cora", verbose=False); r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask; assert int(h.sum()) > 0
    r2.y[h] = (real.y[h] + 3) % real.num_classes
    a, _ = _run(real); b, _ = _run(r2)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y) and torch.equal(a.edge_weight, b.edge_weight)


def test_deterministic_and_seed_changes_it():
    real = load_dataset("cora", verbose=False)
    a, _ = _run(real); b, _ = _run(real); c, _ = _run(real, seed=1)
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_weight, b.edge_weight) and not torch.equal(a.x, c.x)


def test_dense_output_symmetric_no_self_loops_and_epsilon():
    real = load_dataset("cora", verbose=False)
    g, info = _run(real, 0.01)
    n = g.num_nodes
    assert (g.edge_index[0] != g.edge_index[1]).all() and g.edge_index.size(1) == n * (n - 1) and info["edge_density"] == 1.0
    assert ((g.edge_weight > 0) & (g.edge_weight < 1)).all()
    d = {tuple(e): w for e, w in zip(g.edge_index.t().tolist(), g.edge_weight.tolist())}
    assert all(abs(d[(i, j)] - d[(j, i)]) < 1e-6 for (i, j) in list(d)[:200])
    g2, i2 = _run(real, 0.01, epsilon="authors")
    assert i2["epsilon"] == 0.05 and g2.edge_index.size(1) < g.edge_index.size(1) and (g2.edge_weight > 0.05).all()


def test_memory_guard_predicts_and_settings():
    from methods.gcond import adapter as A
    from methods.gcond.ratios import nearest_row
    real = load_dataset("cora", verbose=False); old = A.total_ram_bytes
    A.total_ram_bytes = lambda: 1000
    try:
        g, info = _run(real)
    finally:
        A.total_ram_bytes = old
    assert g is None and info["status"] == "OOM" and info["oom_type"] == "PredictedMemoryError" and "PREDICTED" in info["oom_message"]
    assert nearest_row("cora", 27) == (0.25, 35) and nearest_row("cora", 81) == (0.5, 70) and nearest_row("ogbn-arxiv", 454) == (0.005, 454)


def test_gpu_path_with_fake_gpu():
    """No GPU here: tests/fakegpu.py enforces CUDA's device rules on CPU; result must equal the CPU run."""
    from fakegpu import fake_gpu
    real = load_dataset("cora", verbose=False)
    cpu, _ = _run(real)
    with fake_gpu():
        g, info = _run(real, device="cuda:0")
    assert info["status"] == "ok", info.get("oom_message") or info
    assert torch.equal(g.y, cpu.y) and g.edge_index.device.type == "cpu" and not getattr(g.x, "_fakegpu", False)


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k, flush=True)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=5)
    sys.exit(bad)
