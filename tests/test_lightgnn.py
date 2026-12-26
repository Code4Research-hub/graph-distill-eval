"""python tests/test_lightgnn.py  (CPU, Cora): memory-light real-graph inference == PyG forward / same task scores"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch_geometric.data import Data
from common.lightgnn import RealOps, LightInferenceError, get_ops
from dataset_loader import load_dataset
from downstream.nc.models import MODELS


def _graph(n=300, e=2500, seed=0, loops=True, dups=True):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, e), generator=g)
    ei = torch.cat([ei, ei.flip(0)], 1)
    if not loops:
        ei = ei[:, ei[0] != ei[1]]
    if dups:
        ei = torch.cat([ei, ei[:, :100]], 1)                 # duplicate edges count as separate messages in PyG
    return ei, torch.randn(n, 40, generator=g)


def test_models_match_pyg_with_self_loops_and_duplicates():
    for loops in (True, False):
        ei, x = _graph(loops=loops)
        ops = RealOps(ei, 300, "cpu")
        for name, cls in MODELS.items():
            torch.manual_seed(1)
            m = cls(40, 7, hidim=64).eval()
            with torch.no_grad():
                a, b = m(x, ei, None, normalized=False), m.forward_real(x, ops)
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-3), (name, loops, float((a - b).abs().max()))


def test_wide_hidden_and_isolated_nodes():
    ei, x = _graph(n=500, e=300)                                # many isolated nodes
    ops = RealOps(ei, 500, "cpu")
    for name, cls in MODELS.items():
        torch.manual_seed(2)
        m = cls(40, 7, hidim=1024).eval()
        with torch.no_grad():
            assert torch.allclose(m(x, ei, None, normalized=False), m.forward_real(x, ops), atol=1e-4, rtol=1e-3), name


def test_verify_catches_a_wrong_layer():
    ei, x = _graph()
    m = MODELS["GCN"](40, 7, hidim=32).eval()
    try:
        RealOps.verify(lambda sub, xs: m.forward_real(xs, sub) + 1.0, lambda xs, e: m(xs, e, None, normalized=False), x, ei, 300, "cpu")
        raise SystemExit("verify did not fail")
    except LightInferenceError:
        pass


def test_decode_chunks_equal():
    from downstream.linkpred.task import LPModel
    z = torch.randn(50, 8); ei = torch.randint(0, 50, (2, 1000))
    assert torch.allclose(LPModel.decode(z, ei, chunk=64), (z[ei[0]] * z[ei[1]]).sum(-1))


def test_task_scores_unchanged_on_cora():
    from downstream.nc.task import NodeClassification, NCConfig
    from downstream.linkpred.task import LinkPrediction, LinkPredConfig
    real = load_dataset("cora", verbose=False)
    g = Data(x=torch.rand(27, real.x.size(1)), y=torch.arange(27) % 7, edge_index=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]), num_nodes=27)
    g.node_mode = real.node_mode; g.feat_norm = {"mode": "row", "gcf_hops": 0}
    g.meta = {"heldout_hash": real.meta["heldout_hash"], "method": "t", "ratio": 0.01, "seed": 0, "lp_edges_removed": False}
    accs = {}
    for light in (True, False):
        r = NodeClassification().run_distilled(g, real, NCConfig(device="cpu", epochs=12, eval_seeds=(0,), light_inference=light))
        accs[light] = {m: v["test_acc_mean"] for m, v in r["models"].items()}
    for m in accs[True]:
        assert abs(accs[True][m] - accs[False][m]) <= 0.01, (m, accs)
    lp = {}
    for light in (True, False):
        r = LinkPrediction().run_distilled(g, real, LinkPredConfig(device="cpu", epochs=20, eval_every=10, hidden=16, out=8,
                                                                    eval_seeds=(0,), light_inference=light))
        lp[light] = r["scores"]["auc_mean"]
    assert abs(lp[True] - lp[False]) < 1e-3, lp


def test_clustering_embed_matches():
    from downstream.clustering import adapter
    real = load_dataset("cora", verbose=False)
    x = real.x[:, :200].float()
    with adapter.load_original() as orig:
        W = adapter.make_model_class(orig)
        torch.manual_seed(0)
        model = W(200, 32, 7)
        ops = RealOps(real.edge_index, real.num_nodes, "cpu")
        a, b = model.embed_real(x, real.edge_index), model.embed_real(x, ops)
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-3)
        # a model trained on a normalised-weight graph (GDEM-like) has normalize=False convs; the REAL graph must still get GCN normalisation
        torch.manual_seed(0)
        nm = W(200, 32, 7, normalized_weights=True)
        nm.load_state_dict(model.state_dict(), strict=False)
        assert torch.allclose(nm.embed_real(x, real.edge_index), model.embed_real(x, real.edge_index), atol=1e-5)
        assert not torch.allclose(nm.embed(x, real.edge_index), model.embed(x, real.edge_index), atol=1e-3)   # the old call differed
        assert all(c.normalize is False for c in nm.online_encoder.convs)                                      # state restored


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
