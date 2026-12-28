"""python tests/test_lp_dense.py  (CPU): dense-graph negative sampling and the link-prediction time limit"""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch_geometric.data import Data
from dataset_loader import load_dataset
from downstream.linkpred import task as T
from downstream.linkpred.task import NegPool, LinkPrediction, LinkPredConfig, auto_time_limit, edge_targets, sample_negatives


def _graph(n, dens, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.rand(n, n, generator=g) < dens
    A = A | A.t(); A.fill_diagonal_(False)
    return A.nonzero().t()


def test_sparse_graph_is_bit_identical_to_the_old_sampler():
    n = 400
    pos, _, codes = edge_targets(_graph(n, 0.03), None, n)
    assert codes.numel() <= T.DENSE_FRAC * n * (n - 1)
    pool = NegPool(n, codes, pos.size(1)); assert pool.mode == "rejection"
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    draw = pool.sampler(g1, torch.device("cpu"), 5)
    for _ in range(3):
        assert torch.equal(draw(), sample_negatives(pos.size(1), n, codes, g2))


def test_dense_all_mode_returns_every_nonedge_once():
    n = 120
    pos, _, codes = edge_targets(_graph(n, 0.8), None, n)
    pool = NegPool(n, codes, pos.size(1)); assert pool.mode == "all"
    neg = pool.sampler(torch.Generator().manual_seed(0), torch.device("cpu"), 0)()
    got = set(map(tuple, neg.t().tolist()))
    want = {(u, v) for u in range(n) for v in range(n) if u != v and (u * n + v) not in set(codes.tolist())}
    assert got == want and neg.size(1) == len(want)
    assert neg.size(1) < pos.size(1)                          # the old sampler could stop short of this number; it asked for k = #edges


def test_dense_subset_mode_draws_distinct_nonedges_of_size_k_and_varies():
    n = 150
    pos, _, codes = edge_targets(_graph(n, 0.15), None, n)
    pool = NegPool(n, codes, pos.size(1)); assert pool.mode == "subset"
    draw = pool.sampler(torch.Generator().manual_seed(0), torch.device("cpu"), 0)
    a, b = draw(), draw()
    cs = set(codes.tolist())
    for x in (a, b):
        c = x[0] * n + x[1]
        assert x.size(1) == pos.size(1) and torch.unique(c).numel() == c.numel() and (x[0] != x[1]).all()
        assert not any(int(v) in cs for v in c)
    assert not torch.equal(a, b)
    a2 = NegPool(n, codes, pos.size(1)).sampler(torch.Generator().manual_seed(0), torch.device("cpu"), 0)()
    assert torch.equal(a, a2)                                  # seeded: reproducible


def test_dense_sampling_is_much_faster_than_the_old_sampler():
    n = 1000
    pos, _, codes = edge_targets(_graph(n, 0.75), None, n)
    t = time.time(); sample_negatives(pos.size(1), n, codes, torch.Generator().manual_seed(0)); old = time.time() - t
    pool = NegPool(n, codes, pos.size(1)); draw = pool.sampler(torch.Generator().manual_seed(0), torch.device("cpu"), 0)
    t = time.time(); draw(); new = time.time() - t
    assert new < old / 5, (old, new)


def test_time_limit_gives_timeout_not_oom_and_auto_limit_reads_full_run():
    real = load_dataset("cora", verbose=False)
    res = LinkPrediction().run_full(real, LinkPredConfig(device="cpu", epochs=40, eval_seeds=(0, 1), time_limit=1e-6, time_limit_source="test"))
    assert res["status"] == "TIMEOUT" and res["seeds_completed"] == 0 and res["time_limit_source"] == "test" and "not a memory error" in res["error"]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/linkpred")
        assert auto_time_limit("cora", "heldout", 5, d, 60, 1800)[0] == 1800                      # no reference: fallback
        json.dump({"status": "ok", "seconds": 200.0, "scores": {"runs": [{}] * 5}}, open(f"{d}/linkpred/cora_full_heldout.json", "w"))
        assert auto_time_limit("cora", "heldout", 5, d)[0] == 200.0
        assert auto_time_limit("cora", "heldout", 3, d)[0] == 120.0                                # scaled by seeds
        assert auto_time_limit("cora", "heldout", 1, d)[0] == 60.0                                 # floor
        json.dump({"status": "OOM", "seconds": 5.0}, open(f"{d}/linkpred/cora_full_heldout.json", "w"))
        lim, src = auto_time_limit("cora", "heldout", 5, d, 60, 900)
        assert lim == 900 and "OOM" in src


def test_dense_distilled_graph_runs_end_to_end():
    real = load_dataset("cora", verbose=False)
    n = 60
    ei = _graph(n, 0.8)
    d = Data(x=real.x[:n].clone(), y=real.y[:n].clone(), edge_index=ei)
    d.meta = {"method": "dense", "ratio": 0.02, "seed": 0, "edge_split_hash": None, "lp_edges_removed": False, "size": None, "byte_ratio": None}
    d.feat_norm = {"mode": "none", "gcf_hops": 0}
    res = LinkPrediction().run_distilled(d, real, LinkPredConfig(device="cpu", epochs=20, eval_seeds=(0,), eval_every=10))
    assert res["status"] == "ok" and res["negative_sampling"]["mode"] == "all" and 0.0 <= res["scores"]["auc_mean"] <= 1.0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
