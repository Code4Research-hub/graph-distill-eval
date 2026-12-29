# Kaggle cell: one method on all datasets/ratios with NC, clustering, link prediction and the GNN-free score.
# Link prediction on a DISTILLED graph has a time limit = the measured time of the full-graph link-prediction run on the same dataset
# (so the full-graph run goes first for each dataset). Over the limit -> status TIMEOUT (not OOM, no scores).
import json, os, subprocess, sys, torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2"
assert os.path.exists("methods/gcgp/adapter.py")  # (checks the folder only), "Run this from inside the graph_distill_eval folder"
print("GPU:", torch.cuda.get_device_name(0))

METHOD    = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GDE_METHOD", "gcgp")   # python run_all.py bonsai  |  GDE_METHOD=bonsai
DATASETS  = ["cora", "citeseer", "pubmed", "photo", "computers", "cs", "physics",
             "flickr", "ogbn-arxiv", "reddit", "ogbn-products"]   # the largest graphs run last
RATIOS    = [0.005, 0.01, 0.03]
TASKS     = ["nc", "clustering", "linkpred", "gwcca"]
SPLIT_GAT = ["reddit", "ogbn-products"]   # here GAT runs last, on its own, and saves to results_gat/
RUN_GAT   = True                          # False = leave the slow GAT runs for another session
SEED      = 0
LP_CLEAN  = False   # True = only link prediction, leak-free, saved to distilled_lp/ and results_lp/
LP_LIMIT_FLOOR    = 60      # seconds: never limit a link-prediction run below this
LP_LIMIT_FALLBACK = 1800    # seconds: used when the full-graph run of that dataset has no usable result (missing or OOM)

# Separate, labelled variants: same method with other method kwargs, on a few datasets, in its OWN folders (never mixed with the default run).
# Bonsai: the authors' code does not sample (the default run); its dense distance matrix is n_train^2, so on the three big graphs we add the
# authors' own commented-out example (rknn_sample_frac=0.05) as a variant.
# "bytes": Bonsai's ORIGINAL budget (ratio = its fraction of the full graph's bytes); the node count is whatever comes out, shown in the summary.
VARIANTS = {"bonsai": [("sampled", ["flickr", "ogbn-arxiv", "reddit", "ogbn-products"], {"rknn_sample_frac": 0.05}),
                       ("bytes", None, {"budget": "bytes"})]}      # None = all DATASETS

# Methods that are only an EXTRA row for the cases where the authors' code runs out of memory: only these (dataset -> ratios) are run.
# clustgdd_mem = ClustGDD with a memory-efficient evaluation order (same maths), for the ogbn-arxiv 3% and Reddit failures of `clustgdd`.
ONLY = {"clustgdd_mem": {"ogbn-arxiv": [0.03], "reddit": [0.005, 0.01, 0.03]}}
if METHOD in ONLY:
    DATASETS = [d for d in DATASETS if d in ONLY[METHOD]]

LP_FLAG = ["--lp-remove-edges"] if LP_CLEAN else []
GRAPHS  = "distilled_lp" if LP_CLEAN else "distilled"
RESULTS = "results_lp" if LP_CLEAN else "results"
if LP_CLEAN:
    TASKS = ["linkpred"]

def load(path):
    """Contents of a result file, or {} if there is no readable file."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}

def stale_oom(info):
    """A distill result written by the OLD Bonsai guard (it refused when n_train^2 > 8e8 without trying): run it again with the new guard."""
    return info.get("status") == "OOM" and "dense WL distance matrix would hold" in str(info.get("oom_message", ""))

def run(script, args, result):
    print(">>", script, *args, flush=True)
    code = subprocess.run([sys.executable, "-W", "ignore", script, *map(str, args), *LP_FLAG]).returncode
    if code == -9:                        # killed by the system: almost always out of RAM, so record it
        os.makedirs(os.path.dirname(result), exist_ok=True)
        with open(result, "w") as f:
            json.dump({"status": "OOM", "oom_type": "killed, exit code -9 (likely host RAM)",
                       "stage": script, "args": list(map(str, args))}, f, indent=2)
    if code:
        print(f"!! exit code {code}, continuing", flush=True)

summary, gat_jobs = [], []
LPT = ["--time-limit", "auto", "--time-limit-floor", LP_LIMIT_FLOOR, "--time-limit-fallback", LP_LIMIT_FALLBACK]


def evaluate(task, name, common, out, gr, tag="", extra=()):
    result = f"{out}/{task}/{name}_heldout.json"
    if load(result).get("status") in (None, "OOM"):   # an old OOM is tried again, a finished run (or TIMEOUT) is skipped
        run("evaluate.py", ["--task", task, *common, "--distilled-dir", gr, "--out", out, *extra,
                            *(LPT if task == "linkpred" else [])], result)
    label = task + (" (GAT)" if out.startswith("results_gat") or out.endswith("_gat") else "")
    summary.append((name + tag, label, load(result).get("status", "FAILED")))

def one_pass(datasets, gr, res, res_gat, kw=(), tag=""):
    gat_jobs = []
    for ds in datasets:
        if "linkpred" in TASKS and not tag:     # (variants reuse the default run's full-graph time) the full-graph run first: its time is the limit for this dataset's distilled link-prediction runs
            full = f"{res}/linkpred/{ds}_full_heldout.json"
            if load(full).get("status") in (None, "OOM"):
                run("evaluate.py", ["--task", "linkpred", "--dataset", ds, "--full", "--out", res], full)
            summary.append((f"{ds}_full{tag}", "linkpred", load(full).get("status", "FAILED")))
        for r in (ONLY.get(METHOD, {}).get(ds) or RATIOS):
            name   = f"{ds}_{METHOD}_r{r}_s{SEED}"
            graph  = f"{gr}/{METHOD}/{ds}/{name}"
            common = ["--dataset", ds, "--method", METHOD, "--ratio", r, "--seed", SEED]   # kw (method kwargs) go to distill.py only
            if not os.path.exists(graph + ".pt") and ("status" not in load(graph + ".json") or stale_oom(load(graph + ".json"))):
                run("distill.py", [*common, *kw, "--out", gr], graph + ".json")
            info = load(graph + ".json")
            if not os.path.exists(graph + ".pt"):
                summary.append((name + tag, "distill", info.get("status", "FAILED")))
                continue
            summary.append((name + tag, "distill", f"ok, {info.get('num_nodes', info.get('n_syn_achieved', '?'))} nodes (asked {info.get('n_syn_requested', '?')}), {info.get('num_edges', '?')} edges"))
            for t in TASKS:
                split = t == "nc" and ds in SPLIT_GAT
                evaluate(t, name, common, res, gr, tag, extra=["--models", "GCN", "GIN"] if split else [])
                if split:
                    gat_jobs.append((name, common))

    if RUN_GAT:
        for name, common in gat_jobs:
            evaluate("nc", name, common, res_gat, gr, tag, extra=["--models", "GAT"])

one_pass(DATASETS, GRAPHS, RESULTS, "results_gat")
for vname, vds, vkw in VARIANTS.get(METHOD, []):
    one_pass(vds or DATASETS, f"{GRAPHS}_{METHOD}_{vname}", f"{RESULTS}_{METHOD}_{vname}", f"results_gat_{METHOD}_{vname}",
             kw=["--method-kwargs", json.dumps(vkw)], tag=f" [{vname}]")

print("\n=== Summary ===")
for name, step, s in summary:
    print(f"{name:36s} {step:12s} {s}")
