"""python tests/test_clustgdd_mem.py  (CPU, Cora): the memory-efficient ClustGDD gives the same graph as the authors' evaluation order"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from dataset_loader import load_dataset
from methods import get_method

HP = {"preep": 20, "postep": 60}


def _pair(r=0.03, seed=0):
    real = load_dataset("cora", verbose=False)
    a, ia = get_method("clustgdd")(device="cpu", hparams=HP).run(real, r, seed)
    b, ib = get_method("clustgdd_mem")(device="cpu", hparams=HP).run(real, r, seed)
    return real, a, b, ia, ib


def test_same_graph_as_original_order():
    real, a, b, ia, ib = _pair()
    assert ia["status"] == ib["status"] == "ok" and b.num_nodes == a.num_nodes == int(0.03 * real.num_nodes)
    assert torch.equal(a.y, b.y) and torch.equal(a.edge_index, b.edge_index)
    assert (a.edge_weight - b.edge_weight).abs().max() <= 1e-5 * a.edge_weight.abs().max()
    assert (a.x - b.x).abs().max() <= 1e-4 * a.x.abs().max()
    assert ib["method"] == "clustgdd_mem" and "MEMORY-EFFICIENT" in ib["variant"] and ib["gpu_estimate_bytes"]["refusion"] > 0


def test_operator_matches_the_propagation_chain():
    from methods.clustgdd_mem.efficient import propagation_operator
    torch.manual_seed(0); G = torch.rand(30, 30); G.fill_diagonal_(0); f = torch.randn(30, 5); al, T = 0.8, 4
    p = f; t = (1 - al) * p
    for _ in range(T - 1):
        p = al * (G @ p); t = t + (1 - al) * p
    assert torch.allclose(propagation_operator(G, al, T) @ f, t, atol=1e-5)


def test_compress_edges_equals_dense_pt_s_p():
    from methods.clustgdd_mem.efficient import compress_edges
    torch.manual_seed(1); n, k = 50, 7
    cl = torch.randint(0, k, (n,)); cl[:k] = torch.arange(k)
    S = (torch.rand(n, n) < 0.2).float() * torch.rand(n, n)
    P = torch.nn.functional.one_hot(cl, k).float(); P = P / P.sum(0, keepdim=True)
    ref = P.t() @ S @ P; ref.fill_diagonal_(0)
    s, d = S.nonzero(as_tuple=True)
    out = compress_edges(s, d, S[s, d], cl, torch.bincount(cl, minlength=k).float(), k, chunk=37)
    assert torch.allclose(out, ref, atol=1e-6)


def test_gpu_path_with_fake_gpu():
    from fakegpu import fake_gpu
    real = load_dataset("cora", verbose=False)
    cpu, _ = get_method("clustgdd_mem")(device="cpu", hparams=HP).run(real, 0.01, 0)
    with fake_gpu():
        g, info = get_method("clustgdd_mem")(device="cuda:0", hparams=HP).run(real, 0.01, 0)
    assert info["status"] == "ok", info.get("oom_message") or info
    assert torch.equal(g.y, cpu.y) and g.edge_index.device.type == "cpu"


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k, flush=True)
            except Exception: bad += 1; print("FAIL", k); traceback.print_exc(limit=4)
    sys.exit(bad)
