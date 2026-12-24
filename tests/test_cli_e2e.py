"""End to end THROUGH THE COMMAND-LINE ENTRY POINTS: distill.main -> evaluate.main (nc, clustering, linkpred; distilled and --full).
Uses a throwaway method (dense, weighted, normalized graph like GDEM's) written into methods/ for the duration of the test.
python tests/test_cli_e2e.py   (CPU, Cora, few epochs)"""
import glob, json, os, shutil, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import distill, evaluate

ADAPTER = '''
import torch
from torch_geometric.data import Data
from methods.base import BaseDistiller

class Distiller(BaseDistiller):
    name = "zz_e2e"; ratio_definition = "synthetic nodes / all nodes"
    def distill_raw(self, data, ratio, seed):
        g = torch.Generator().manual_seed(seed)
        n = int(ratio * data.num_nodes)
        return torch.rand(n, data.x.size(1), generator=g), torch.arange(n) % data.num_classes
    def to_pyg(self, raw, data):
        x, y = raw; n = x.size(0)
        A = torch.rand(n, n); A = (A + A.T) / 2; A = A / A.sum(1, keepdim=True)
        ei = A.nonzero(as_tuple=False).T
        out = Data(x=x, y=y, edge_index=ei, edge_weight=A[ei[0], ei[1]], num_nodes=n)
        out.edge_weight_is_normalized = True
        out.feat_norm = {"mode": "row"}
        return out
'''


def test_distill_then_evaluate_cli():
    mdir = os.path.join(ROOT, "methods", "zz_e2e")
    os.makedirs(mdir, exist_ok=True)
    open(os.path.join(mdir, "__init__.py"), "w").close()
    open(os.path.join(mdir, "adapter.py"), "w").write(ADAPTER)
    tmp = tempfile.mkdtemp()
    try:
        out, res = os.path.join(tmp, "distilled"), os.path.join(tmp, "results")
        assert distill.main(["--dataset", "cora", "--method", "zz_e2e", "--ratio", "0.01", "--out", out]) == 0
        info = json.load(open(glob.glob(os.path.join(out, "zz_e2e", "cora", "*.json"))[0]))
        assert info["status"] == "ok" and info["num_nodes"] == 27 and info["num_edges"] > 0
        assert glob.glob(os.path.join(out, "zz_e2e", "cora", "*.pt")) and glob.glob(os.path.join(out, "node_sets", "*.pt"))
        common = ["--dataset", "cora", "--distilled-dir", out, "--out", res, "--eval-seeds", "1"]
        assert evaluate.main(["--task", "nc", "--method", "zz_e2e", "--ratio", "0.01", "--models", "GCN", "--epochs", "3"] + common) == 0
        kw = json.dumps({"epochs_p1": 3, "epochs_p2": 3, "overrides": {"hidden_dim": 32}})
        assert evaluate.main(["--task", "clustering", "--method", "zz_e2e", "--ratio", "0.01", "--task-kwargs", kw] + common) == 0
        assert evaluate.main(["--task", "gwcca", "--method", "zz_e2e", "--ratio", "0.01", "--task-kwargs", '{"ds": [4], "coarsening": false}'] + common) == 0
        assert evaluate.main(["--task", "nc", "--full", "--models", "GCN", "--epochs", "3"] + common) == 0
        assert evaluate.main(["--task", "clustering", "--full", "--task-kwargs", kw] + common) == 0
        files = glob.glob(os.path.join(res, "*", "*.json"))
        assert len(files) == 5, files
        for f in files:
            assert json.load(open(f))["status"] == "ok", f
    finally:
        shutil.rmtree(mdir, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


def test_gcgp_and_linkpred_cli():
    """GCGP (real adapter, 3 epochs) through distill.py, with and without the link-prediction edge removal, then all three tasks."""
    tmp = tempfile.mkdtemp()
    try:
        kw = json.dumps({"hparams": {"epochs": 3}})
        out, res = os.path.join(tmp, "distilled"), os.path.join(tmp, "results")
        for extra, d in (([], "plain"), (["--lp-remove-edges"], "removed")):
            assert distill.main(["--dataset", "cora", "--method", "gcgp", "--ratio", "0.01", "--method-kwargs", kw,
                                 "--out", os.path.join(out, d)] + extra) == 0
            info = json.load(open(glob.glob(os.path.join(out, d, "gcgp", "cora", "*.json"))[0]))
            assert info["status"] == "ok" and info["num_nodes"] == 27 and info["lp_edges_removed"] == bool(extra)
            assert info["graph"]["directed_edges"] > 0 and info["alpha_grad_first_step"] > 0
        common = lambda d, extra: ["--dataset", "cora", "--distilled-dir", os.path.join(out, d), "--out", os.path.join(res, d),
                                   "--eval-seeds", "1", "--method", "gcgp", "--ratio", "0.01"] + extra
        small = json.dumps({"epochs": 20, "eval_every": 10, "hidden": 16, "out": 8})
        kw_c = json.dumps({"epochs_p1": 3, "epochs_p2": 3, "overrides": {"hidden_dim": 32}})
        for d, extra in (("plain", []), ("removed", ["--lp-remove-edges"])):
            assert evaluate.main(["--task", "nc", "--models", "GCN", "--epochs", "3"] + common(d, extra)) == 0
            assert evaluate.main(["--task", "clustering", "--task-kwargs", kw_c] + common(d, extra)) == 0
            assert evaluate.main(["--task", "linkpred", "--task-kwargs", small] + common(d, extra)) == 0
        lp = {d: json.load(open(glob.glob(os.path.join(res, d, "linkpred", "*.json"))[0])) for d in ("plain", "removed")}
        assert lp["plain"]["status"] == lp["removed"]["status"] == "ok"
        assert lp["plain"]["leaky"] is True and lp["removed"]["leaky"] is False
        assert lp["plain"]["edge_split_hash"] == lp["removed"]["edge_split_hash"]
        assert evaluate.main(["--task", "linkpred", "--full", "--task-kwargs", small, "--dataset", "cora",
                              "--out", os.path.join(res, "full"), "--eval-seeds", "1"]) == 0
        # a mismatching split definition between distill and evaluate is refused (exit 3), not silently scored
        assert evaluate.main(["--task", "linkpred", "--task-kwargs", small, "--lp-edge-seed", "7"]
                             + common("removed", ["--lp-remove-edges"])) == 3
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_distill_then_evaluate_cli(); print("ok test_distill_then_evaluate_cli")
    test_gcgp_and_linkpred_cli(); print("ok test_gcgp_and_linkpred_cli")
