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

## Downstream evaluation
`python evaluate.py --task nc|clustering|linkpred --dataset cora --method gdem --ratio 0.02` (distilled) or `... --full` (full-graph baseline).
Tasks live in `downstream/<task>/` and register in `downstream/base.py`; NC done (see `downstream/nc/DOCUMENTATION.md`),
node clustering done (DiffClus, `downstream/clustering/DOCUMENTATION.md`), link prediction (`downstream/linkpred/DOCUMENTATION.md`, shared edge split in `common/edges.py`, `--lp-remove-edges` on distill.py/evaluate.py). Results go to `results/<task>/*.json`.

## Loader notes
Returns clean PyG Data: undirected, coalesced, self-loops removed, long labels, bool masks, plus `data.meta`.
Handles: unknown name (with suggestions), missing deps, download retries + purge of a corrupt cache,
disk-space and RAM pre-checks, OOM -> `DatasetOOMError`, OGB prompt/torch.load compatibility, NaN features.

## Budget and size accounting (decided)
Control: `n_syn = int(r*N)` for every method (adapters translate it, pipelines untouched); structure-free methods are out of scope;
labels may be soft (`y_soft`, kept as is, NC trains on them). Every distilled graph gets, in `meta` and the json: `n_syn_requested`,
`n_syn_achieved`, `n_syn_gap`, `size` (nodes, undirected edge pairs, feature_bytes, edge_bytes, total_bytes = features + edges, label_bytes
SEPARATE), `real_size`, and `node_ratio / edge_ratio / byte_ratio`. Storage convention (identical for every graph, see `common/size.py`):
features dense float32 (sparse variant also reported); edges = undirected pairs, 8 B each + 4 B if weighted; labels outside the total
(hard 4 B/node, soft 4*C B/node). ratio grid (decided): 0.5%, 1%, 3% for every dataset (`--common-ratios`); grid points with fewer nodes than classes get status TOO_FEW_NODES.

## Ratio and node modes (decided)
Project ratio = synthetic nodes / ALL nodes (`n_syn = int(r*N)`), for every method; native ratios are recorded in metadata.
`--node-mode heldout|all|split` (loader arg `node_mode`) sets which nodes' labels distillation may use:
- `heldout` (default): fixed class-stratified seeded held-out set (`--heldout-frac`, default 0.20 = GUESS; `--heldout-seed`, default 0,
  independent of the run seed) is never used; downstream evaluates on it.
- `all`: every node/label. `split`: public train split (shared random split if none exists); val+test held out.
Data carries `distill_mask`, `heldout_mask`, hashes in `meta`; each distilled graph carries `heldout_idx`, `distill_idx`,
`node_mode`; `distilled/node_sets/*.pt` stores the sets once for the downstream phase.

## Tested
GDEM adapter: full flow ran on CPU (Cora, ratio 0.25, tiny epochs) with the real original agent/feat_init/dataset/utils code, using test-only shims for .cuda(), torch_sparse, deeprobust and stub model files. Not run on a GPU.
Cora, CiteSeer, PubMed, skeleton with a dummy method (tests/test_skeleton.py). Photo/Computers/CS/Physics, Flickr, Reddit and
OGB could not be downloaded from my sandbox (network allowlist), so those are untested on real data.


## Methods
`gdem` (methods/gdem), `gcgp` (methods/gcgp: structure-learning variant, see its DOCUMENTATION.md).


## Optional GNN-free score (`--task gwcca`)
`python evaluate.py --task gwcca --dataset cora --method gcgp --ratio 0.01` scores a saved distilled graph with the GW-CCA evaluator (S1/S2)
beside scrambled / shuffled / random-node / coarsening references of the same size. See `downstream/gwcca/DOCUMENTATION.md`
(feature space, edge direction, negative-weight and small-graph handling). It changes nothing in distillation or the other tasks.

## Method: CGC
`python distill.py --dataset cora --method cgc --ratio 0.01` (needs `pip install faiss-cpu`; CPU, seconds). Graph-generating CGC only.
See `methods/cgc/DOCUMENTATION.md` (ratio/budget translation, feature space, borrowed hyper-parameters, code-vs-paper checks, edge counts).


## Memory-light evaluation on big real graphs (`common/lightgnn.py`)
All three tasks train on the (small) distilled graph and then run the GNN on the FULL real graph. PyG builds one message vector per edge
for that (Reddit, hidden 1024: 438 GiB). The real-graph forward now uses sparse products instead (GCN, GIN: one sparse matmul; GAT with one
head: a sparse matmul whose values are scalar attention coefficients), same weights, same maths (differences ~1e-6). On by default; every
task config has `light_inference` (set False for the old PyG path). A once-per-graph self-check compares it with the PyG forward on a
400-node subgraph and stops with an error if they ever differ (e.g. a PyG version change). Link-prediction decoding is chunked.
Reddit-size synthetic pass on 4 CPU cores (233k nodes, 115M directed edges, hidden 1024, 41 classes): GCN 1.3 s, GIN 1.4 s, GAT 19 s,
host RAM peak 8 to 11.5 GB. Not run on a GPU. Training the FULL-graph baseline on Reddit still needs per-edge vectors and is out of scope.
**Clustering fix found on the way:** a DiffClus model trained on a normalised-weight graph (GDEM-type, `edge_weight_is_normalized`) had its
convs switched to `normalize=False`, and that setting leaked into the embedding of the REAL graph (raw neighbour sums, no self loops).
`embed_real` now always uses GCN normalisation. Clustering scores of GDEM-type graphs computed before this change are affected; NC and
link prediction already set normalisation correctly. Unweighted graphs (GCGP, CGC) are unchanged.


## Clustering baseline on the big datasets (mini-batch DiffClus)
`python evaluate.py --task clustering --full --dataset reddit` (also flickr, ogbn-arxiv, ogbn-products) trains DiffClus on METIS partition
mini-batches of ~20k nodes (`pip install pymetis`), embeds the whole graph with the memory-light inference, and uses EXTRAPOLATED settings
(median of the pubmed/computers/cs/physics tuned values; not tuned). Distilled graphs keep the original full-batch trainer and use the same values.
Options via `--task-kwargs`, e.g. `'{"batch_nodes": 20000, "parts_per_batch": 4, "minibatch": "auto"}'`. See `downstream/clustering/DOCUMENTATION.md`.

## DeepCGC
`--method deepcgc` (Gao et al., TKDE 2026; `methods/deepcgc/DOCUMENTATION.md`): structured variant only, originals unmodified, `pip install faiss-cpu pyyaml`.
Hyper-parameters come from the authors' yaml (cora, citeseer, arxiv, flickr, reddit; nearest native size, `borrowed` unless within 10 %) or the argparse
defaults (other datasets, flagged). The original's two `exit(0)` calls are reported as `NO_CONFIG`, never as success. Its structured graphs are
(nearly) edgeless; check `graph.undirected_edges` in the json.

## Link prediction on dense graphs, time limit
Dense distilled graphs (GCGP) use a one-off list of non-edges for negatives (sparse graphs unchanged, bit-identical). `evaluate.py --task linkpred` on a distilled
graph has a time limit equal to the full-graph run's time on that dataset (`--time-limit auto|off|seconds`, floor 60 s, fallback 1800 s); over it: status `TIMEOUT`.
`kaggle/run_all.py` is the all-datasets runner cell. See `downstream/linkpred/DOCUMENTATION.md`.


## Bonsai (ICLR 2025)
`--method bonsai` selects real nodes (see methods/bonsai/DOCUMENTATION.md). Default `budget=nodes` searches Bonsai's byte fraction to land near n_syn; `--method-kwargs '{"budget":"bytes"}'` is the native meaning. NC uses `loss_mask` (labelled nodes only). Needs no extra packages (torch_sparse shimmed).


## DisCo (WWW 2025)
`--method disco` (needs faiss-cpu). GNN-free node + edge condensation; see methods/disco/DOCUMENTATION.md. Edge threshold default 0.99 (departs from the transductive script's 1.00, which gives nearly edgeless graphs); `--method-kwargs '{"threshold":1.0}'` restores it; cache in `disco_cache/`.

## ClustGDD (KDD 2025)
`--method clustgdd`. Clusters MLP logits of all nodes into n_syn clusters, compresses the graph by the cluster matrix, refines features; transductive agent for all datasets; part of the labelled nodes serve as validation labels (`val_frac`, 0.2). See methods/clustgdd/DOCUMENTATION.md. Expected OOM: dense N x n_syn matrix (products, big Reddit ratios).

## Random and Herding (GCond coreset baselines)
`--method random`, `--method herding` (code: GCond `coreset/`, unmodified; see methods/herding/DOCUMENTATION.md). Real nodes + induced real subgraph; Herding embeddings = GCN trained on the full graph (`embedding="propagated"` for the cheap untrained variant).

## ClustGDD memory-efficient row (`--method clustgdd_mem`)
Same algorithm and outputs as `clustgdd`, evaluated in a memory-lean order for ogbn-arxiv 3% and Reddit; extra row only. `python kaggle/run_all.py clustgdd_mem`. See methods/clustgdd_mem/DOCUMENTATION.md.

## GCond (ICLR 2022)
`--method gcond` (needs `pip install deeprobust --no-deps`). Bi-level gradient matching with a learned edge generator; dense weighted output; transductive agent for all datasets; see methods/gcond/DOCUMENTATION.md. Expected OOM from the n_syn^2 edge generator on the larger ratios.
