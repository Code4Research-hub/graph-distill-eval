# graph_distill_eval

Flow: `dataset_loader.py` -> pick method -> pick ratio -> distill -> PyG graph saved to `distilled/`.

    python distill.py --list
    python distill.py --dataset cora --method <name> --ratio 0.026 --seed 0
    python distill.py --dataset cora --method <name> --all-ratios

Kaggle: `pip install torch_geometric ogb` (needs Internet on). Data goes to /kaggle/working/data
(override with GDE_DATA_ROOT).

## Adding a method
1. Copy `methods/_template/` to `methods/<name>/`; put the original code in `methods/<name>/original/` untouched.
2. `ratios.py`: that method's own ratio definition and per-dataset ratios (not unified).
3. `adapter.py`: fill `distill_raw` (call original code) and `to_pyg` (raw output -> PyG Data).
Registry is automatic. OOM is caught and written as `status: OOM` in the json, never worked around.
Extra output metadata (beyond node/edge counts) goes in `BaseDistiller.finalize`.

## Shared pieces
- `common/gnn.py`: the one GNN every GNN-in-the-loop method must use (placeholder: 2-layer GCN, 256 hidden). Methods declare `uses_gnn` / `gnn_policy`.
- `common/ratios.py`: one common numeric ratio grid (TBD) via `--common-ratios`; each method keeps its own ratio meaning.
- `methods/_isolate.py`: imports original flat-layout code without module-name clashes between methods.
- `--method-kwargs '{...}'` or `@file.json`: per-method options (e.g. hparams). Missing config -> status `NO_CONFIG`.
- Each method folder has a `DOCUMENTATION.md`.

## Loader notes
Returns clean PyG Data: undirected, coalesced, self-loops removed, long labels, bool masks, plus `data.meta`.
Handles: unknown name (with suggestions), missing deps, download retries + purge of a corrupt cache,
disk-space and RAM pre-checks, OOM -> `DatasetOOMError`, OGB prompt/torch.load compatibility, NaN features.

## Ratio and splits (decided)
Project ratio = synthetic nodes / ALL nodes (`n_syn = int(r*N)`), for every method; each method's own native ratio is recorded
in metadata. Distillation uses all nodes and labels. `load_dataset(split="none")` is the default and attaches no masks;
`split="public" | "random" | "auto"` plus `SplitConfig` stay available for downstream tasks (random placeholder: stratified 10/10/80).

## Tested
GDEM adapter: full flow ran on CPU (Cora, ratio 0.25, tiny epochs) with the real original agent/feat_init/dataset/utils code, using test-only shims for .cuda(), torch_sparse, deeprobust and stub model files. Not run on a GPU.
Cora, CiteSeer, PubMed, skeleton with a dummy method (tests/test_skeleton.py). Photo/Computers/CS/Physics, Flickr, Reddit and
OGB could not be downloaded from my sandbox (network allowlist), so those are untested on real data.
