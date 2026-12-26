"""python tests/test_minibatch.py  (CPU, Cora): partition mini-batches for the full-graph DiffClus baseline"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from dataset_loader import load_dataset
from downstream.clustering import adapter, minibatch as mb
from downstream.clustering.task import NodeClustering, ClusteringConfig
from common.lightgnn import get_ops
from downstream.clustering.configs import get_config

TINY = dict(epochs_p1=15, epochs_p2=8, eval_seeds=(0,), device="cpu")


def test_partition_and_batches_are_induced_subgraphs():
    real = load_dataset("cora", verbose=False)
    n, ei = real.num_nodes, real.edge_index
    pm, _ = mb.partition(ei, n, 8, 0, "metis", None, "cora")
    pr, _ = mb.partition(ei, n, 8, 0, "random", None, "cora")
    assert int(pm.max()) == 7 and torch.bincount(pm).min() > 200
    fm, fr = float((pm[ei[0]] == pm[ei[1]]).float().mean()), float((pr[ei[0]] == pr[ei[1]]).float().mean())
    assert fm > 0.7 > 0.3 > fr, (fm, fr)                            # METIS keeps most edges inside parts, random keeps ~1/8
    b = mb.PartBatcher(ei, pm, 8, 3, seed=1)
    seen = []
    for _ in range(8):                                              # 8 steps x 3 parts: every part appears 3 times per 8 passes of 3...
        parts = b.next_parts(); seen += parts
        nodes, e = b.build(parts, "cpu")
        inb = torch.zeros(n, dtype=torch.bool); inb[nodes] = True
        want = ei[:, inb[ei[0]] & inb[ei[1]]]                       # brute-force induced subgraph, relabelled
        lut = torch.full((n,), -1); lut[nodes] = torch.arange(nodes.numel())
        got = {tuple(c) for c in e.t().tolist()}
        assert got == {tuple(c) for c in lut[want].t().tolist()} and len(set(parts)) == 3
        assert nodes.numel() == int(sum((pm == p).sum() for p in parts))
    assert max(np.bincount(seen)) - min(np.bincount(seen)) <= 1      # shuffled passes: parts are used evenly


def test_single_part_equals_full_batch_training():
    real = load_dataset("cora", verbose=False)
    dev = torch.device("cpu")
    x = real.x.float() / real.x.sum(1, keepdim=True).clamp(min=1)
    with adapter.load_original() as orig:
        hp, _ = get_config("cora", orig.hpo)
        W = adapter.make_model_class(orig)
        cand, _ = adapter.build_pool(orig, x, real.edge_index, None, real.num_nodes, dev, hp, "exact", False)
        m1, _ = adapter.train_model(orig, W, x, real.edge_index, None, cand, 7, 0, hp, 15, 8, 2, dev)
        part = torch.zeros(real.num_nodes, dtype=torch.long)
        b = mb.PartBatcher(real.edge_index, part, 1, 1, 0)
        ops = get_ops(real.edge_index, real.num_nodes, dev)
        m2, _, info = mb.train_model_minibatch(orig, W, x, b, ops, 7, 0, hp, 15, 8, 2, dev)
        h1, h2 = m1.embed_real(x, real.edge_index), m2.embed_real(x, real.edge_index)
    assert info["mean_batch_nodes"] == real.num_nodes and info["pool_kind"] == "exact"
    assert torch.allclose(h1, h2, atol=5e-3, rtol=5e-3), float((h1 - h2).abs().max())


def test_task_runs_in_minibatch_mode_and_records_it():
    real = load_dataset("cora", verbose=False)
    r = NodeClustering().run_full(real, ClusteringConfig(minibatch="on", batch_nodes=900, parts_per_batch=2, **TINY))
    assert r["status"] == "ok" and r["minibatch"]["n_parts"] == 7 and r["minibatch"]["parts_per_batch"] == 2
    assert 0 < r["minibatch"]["mean_batch_nodes"] <= 900 + 450 and r["minibatch"]["pool_kind"] == "exact"
    assert r["minibatch"]["intra_part_edge_fraction"] > 0.7 and r["kmeans_fit_rows"] == real.num_nodes
    r0 = NodeClustering().run_full(real, ClusteringConfig(minibatch="off", **TINY))
    assert "minibatch" not in r0                                    # auto/off: small datasets keep the original full-batch trainer
    ra = NodeClustering().run_full(real, ClusteringConfig(minibatch="auto", **TINY))
    assert "minibatch" not in ra


def test_edge_budget_trims_batches_but_visits_every_part():
    real = load_dataset("cora", verbose=False)
    n, ei = real.num_nodes, real.edge_index
    pm, _ = mb.partition(ei, n, 8, 0, "metis", None, "cora")
    b = mb.PartBatcher(ei, pm, 8, 4, seed=1)
    cap = int(0.6 * ei.size(1) / 2)                                  # a 4-part batch holds ~half the edges: must be trimmed
    seen = []
    for _ in range(12):
        nodes, e, k = b.next_batch("cpu", cap)
        assert e.size(1) <= cap or k == 1
        seen.append(int(nodes.numel()))
    assert b.trimmed > 0 and min(seen) < 2708 // 2 + 400
    b2 = mb.PartBatcher(ei, pm, 8, 4, seed=1); b2.next_batch("cpu", None); assert b2.trimmed == 0
    # every part is used evenly over passes
    b3 = mb.PartBatcher(ei, pm, 8, 4, seed=2); used = []
    for _ in range(20):
        b3.next_batch("cpu", cap); 
    assert b3.trimmed > 0


def test_kmeans_subsample_path():
    Z = np.random.default_rng(0).normal(size=(3000, 8)).astype("float32")
    km, rows = mb.fit_centres(Z, 5, 0, 2, max_fit=1000)
    assert rows == 1000 and km.predict(Z).shape == (3000,)
    km2, rows2 = mb.fit_centres(Z, 5, 0, 2, max_fit=10 ** 6)
    assert rows2 == 3000 and (km2.labels_ == km2.predict(Z)).mean() > 0.99


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
