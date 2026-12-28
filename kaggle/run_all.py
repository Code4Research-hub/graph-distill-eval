# Kaggle cell: one method on all datasets/ratios with NC, clustering, link prediction and the GNN-free score.
# Link prediction on a DISTILLED graph has a time limit = the measured time of the full-graph link-prediction run on the same dataset
# (so the full-graph run goes first for each dataset). Over the limit -> status TIMEOUT (not OOM, no scores).
import json, os, subprocess, sys, torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2"
assert os.path.exists("methods/gcgp/adapter.py"), "Run this from inside the graph_distill_eval folder"
print("GPU:", torch.cuda.get_device_name(0))

METHOD    = "gcgp"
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

def evaluate(task, name, common, out=RESULTS, extra=()):
    result = f"{out}/{task}/{name}_heldout.json"
    if load(result).get("status") in (None, "OOM"):   # an old OOM is tried again, a finished run (or TIMEOUT) is skipped
        run("evaluate.py", ["--task", task, *common, "--distilled-dir", GRAPHS, "--out", out, *extra,
                            *(LPT if task == "linkpred" else [])], result)
    label = task + (" (GAT)" if out == "results_gat" else "")
    summary.append((name, label, load(result).get("status", "FAILED")))

for ds in DATASETS:
    if "linkpred" in TASKS:     # the full-graph run first: its time is the limit for this dataset's distilled link-prediction runs
        full = f"{RESULTS}/linkpred/{ds}_full_heldout.json"
        if load(full).get("status") in (None, "OOM"):
            run("evaluate.py", ["--task", "linkpred", "--dataset", ds, "--full", "--out", RESULTS], full)
        summary.append((f"{ds}_full", "linkpred", load(full).get("status", "FAILED")))
    for r in RATIOS:
        name   = f"{ds}_{METHOD}_r{r}_s{SEED}"
        graph  = f"{GRAPHS}/{METHOD}/{ds}/{name}"
        common = ["--dataset", ds, "--method", METHOD, "--ratio", r, "--seed", SEED]
        if not os.path.exists(graph + ".pt") and "status" not in load(graph + ".json"):
            run("distill.py", [*common, "--out", GRAPHS], graph + ".json")
        info = load(graph + ".json")
        if not os.path.exists(graph + ".pt"):
            summary.append((name, "distill", info.get("status", "FAILED")))
            continue
        summary.append((name, "distill", f"ok, {info.get('num_edges', '?')} edges"))
        for t in TASKS:
            split = t == "nc" and ds in SPLIT_GAT
            evaluate(t, name, common, extra=["--models", "GCN", "GIN"] if split else [])
            if split:
                gat_jobs.append((name, common))

if RUN_GAT:
    for name, common in gat_jobs:
        evaluate("nc", name, common, out="results_gat", extra=["--models", "GAT"])

print("\n=== Summary ===")
for name, step, s in summary:
    print(f"{name:36s} {step:12s} {s}")
