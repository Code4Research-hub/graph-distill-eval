"""python tests/test_coreset.py  (CPU, Cora): Random and Herding (GCond coreset baselines)"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dataset_loader import load_dataset
from methods import get_method


def _run(m, real, r=0.01, seed=0, **kw):
    return get_method(m)(device="cpu", **kw).run(real, r, seed)


def test_exact_budget_real_nodes_induced_subgraph():
    real = load_dataset("cora", verbose=False)
    for m in ("random", "herding"):
        for r in (0.005, 0.01, 0.03):
            g, info = _run(m, real, r)
            idx = g.orig_idx
            assert info["status"] == "ok" and g.num_nodes == int(r * real.num_nodes) and len(set(idx.tolist())) == g.num_nodes
            assert real.distill_mask[idx].all() and torch.equal(g.y, real.y[idx])
            from torch_geometric.utils import subgraph
            ei, _ = subgraph(idx, real.edge_index, relabel_nodes=True, num_nodes=real.num_nodes)
            assert torch.equal(g.edge_index, ei)
            assert sum(info["class_budget"].values()) == g.num_nodes


def test_heldout_labels_never_reach_the_selection():
    real = load_dataset("cora", verbose=False); r2 = copy.copy(real); r2.y = real.y.clone()
    h = real.heldout_mask; r2.y[h] = (real.y[h] + 3) % real.num_classes
    for m in ("random", "herding"):
        a, _ = _run(m, real, 0.01, embedding="propagated") if m == "herding" else _run(m, real)
        b, _ = _run(m, r2, 0.01, embedding="propagated") if m == "herding" else _run(m, r2)
        assert torch.equal(a.orig_idx, b.orig_idx)


def test_deterministic_and_seed_changes_random():
    real = load_dataset("cora", verbose=False)
    a, _ = _run("random", real); b, _ = _run("random", real); c, _ = _run("random", real, seed=1)
    assert torch.equal(a.orig_idx, b.orig_idx) and not torch.equal(a.orig_idx, c.orig_idx)


def test_herding_matches_authors_loop_on_given_embeddings():
    """The adapter's selection equals the authors' Herding class run directly on the same embeddings (propagated option)."""
    from methods import _coreset as C
    from types import SimpleNamespace
    real = load_dataset("cora", verbose=False)
    sel, info = C.select("Herding", real, 0.01, {"embedding": "propagated"}, 0)
    lab = real.distill_mask.nonzero(as_tuple=True)[0].numpy(); y = real.y.numpy()
    ds = SimpleNamespace(feat_train=np.zeros((len(lab), 1)), labels_train=y[lab], idx_train=lab)
    ac = C.authors_classes()
    with C._cuda_string_noop():
        ag = ac.Herding(ds, SimpleNamespace(reduction_rate=info["reduction_rate_used"]), device="cpu")
    from common.features import apply_feature_norm, default_mode, fit_feature_norm
    xn = apply_feature_norm(real.x.float(), fit_feature_norm(real.x.float(), default_mode("cora"), real.distill_mask))
    emb = C.propagated_embeddings(xn, real.edge_index)
    assert np.array_equal(ag.select(emb), sel)


def test_herding_gcn_embeddings_recorded():
    real = load_dataset("cora", verbose=False)
    g, info = _run("herding", real, 0.005)
    assert info["embedding"] == "gcn" and info["gcn_train_nodes"] + info["gcn_val_nodes"] == int(real.distill_mask.sum())


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k, flush=True)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=4)
    sys.exit(bad)
