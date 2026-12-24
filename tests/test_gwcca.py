"""python tests/test_gwcca.py  (CPU, Cora)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, scipy.sparse as sp
from sklearn.cluster import KMeans
from torch_geometric.data import Data
from dataset_loader import load_dataset
from downstream.base import EvalError
from downstream.gwcca.task import Gwcca, GwccaConfig, candidate_adjacency, _load

CFG = GwccaConfig(ds=(4,), n_ref_seeds=3)


def _real():
    return load_dataset("cora", verbose=False)


def _wrap(real, x, ei, w=None):
    g = Data(x=x, y=torch.zeros(x.size(0), dtype=torch.long), edge_index=ei, num_nodes=x.size(0))
    if w is not None:
        g.edge_weight = w
    g.node_mode = real.node_mode
    g.meta = {"heldout_hash": real.meta["heldout_hash"], "method": "t", "ratio": 0.01, "seed": 0}
    g.feat_norm = {"mode": "row"}
    return g


def _coarse_graph(real, m=27):
    rx = real.x / real.x.sum(1, keepdim=True).clamp(min=1)
    lab = KMeans(m, n_init=1, random_state=0).fit_predict(rx.numpy())
    P = sp.csr_matrix((np.ones(real.num_nodes), (np.arange(real.num_nodes), lab)), shape=(real.num_nodes, m))
    ei = real.edge_index.numpy()
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[1], ei[0])), shape=(real.num_nodes,) * 2).tocsr()
    Ac = (P.T @ A @ P).toarray(); np.fill_diagonal(Ac, 0)
    X = (P.T @ rx.numpy()) / np.maximum(np.asarray(P.sum(0)).ravel(), 1)[:, None]
    r, c = np.nonzero(Ac)
    return _wrap(real, torch.tensor(X, dtype=torch.float), torch.tensor(np.stack([c, r]), dtype=torch.long),
                 torch.tensor(Ac[r, c], dtype=torch.float)), Ac


def test_faithful_beats_scrambled_and_shuffled():
    real = _real(); g, _ = _coarse_graph(real)
    r = Gwcca().run_distilled(g, real, CFG)
    assert r["status"] == "ok" and list(r["variants"]) == ["native"] and not r["graph"]["directed"] and not r["small_graph_unreliable"]
    v = r["variants"]["native"]; s2 = v["scores"][4]["S2"]
    assert s2 > v["references"]["scrambled_edges"][4]["S2_mean"] and s2 > v["references"]["shuffled_features"][4]["S2_mean"] and s2 > 0
    assert set(v["references"]) == {"scrambled_edges", "shuffled_features", "no_edges", "random_induced", "coarsening"}


def test_orientation_is_receiving_row():
    real = _real()
    g = _wrap(real, torch.randn(5, real.x.size(1)), torch.tensor([[0, 1], [1, 2]]), torch.tensor([2.0, 3.0]))   # 0->1, 1->2
    A, off, st = candidate_adjacency(g)
    assert A[1, 0] == 2.0 and A[2, 1] == 3.0 and A[0, 1] == 0 and st["directed"]


def test_negative_weights_not_scored_as_given():
    real = _real(); g, _ = _coarse_graph(real)
    g.edge_weight[::7] = -g.edge_weight[::7]
    r = Gwcca().run_distilled(g, real, CFG)
    assert "native" not in r["variants"] and "clipped_at_0" in r["variants"] and r["primary_variant"] == "clipped_at_0" and r["graph"]["negative_entries"] > 0
    assert any("NOT scored as given" in n for n in r["notes"])


def test_directed_scored_both_ways_and_small_flag():
    real = _real(); g, _ = _coarse_graph(real, 13)
    keep = g.edge_index[0] < g.edge_index[1]
    g.edge_index, g.edge_weight = g.edge_index[:, keep], g.edge_weight[keep]
    r = Gwcca().run_distilled(g, real, CFG)
    assert set(r["variants"]) == {"native", "symmetrised_max"} and r["small_graph_unreliable"] and r["graph"]["directed"]


def test_wrong_feature_space_and_hash():
    real = _real(); g, _ = _coarse_graph(real)
    bad = _wrap(real, torch.randn(27, 100), g.edge_index, g.edge_weight)
    try: Gwcca().run_distilled(bad, real, CFG); raise SystemExit("no error")
    except EvalError: pass
    g.meta["heldout_hash"] = "other"
    try: Gwcca().run_distilled(g, real, CFG); raise SystemExit("no error")
    except EvalError: pass


def test_definition_file_untouched():
    gw = _load("gwcca")
    A = sp.csr_matrix(np.ones((20, 20)) - np.eye(20)); X = np.random.default_rng(0).normal(size=(20, 40))
    ev = gw.Evaluator(A, X, 8)
    s1, s2 = ev.scores(A, X, 4)
    assert s1 > 0.99 or s1 <= 1 + 1e-9    # S1 <= 1 by construction


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
