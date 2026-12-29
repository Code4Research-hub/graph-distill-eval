# DisCo (Xiao, Wang, Liu; WWW 2025) — adapter notes

Original code (BangHonor/DisCo @ 926429c) is in `original/`, byte-identical to the repo and to the 2026-12-29 uploads (`_PROVENANCE.md`).
Run: `python distill.py --dataset cora --method disco --ratio 0.01 [--method-kwargs '{"threshold":1.0}']`; needs `pip install faiss-cpu` (nothing else: torch_sparse/torch_scatter/ogb/deeprobust/torchvision are stubbed).
Cache of the edge predictor / teacher / features: `disco_cache/` in the repo (override: `cache_dir` kwarg or env `GDE_DISCO_CACHE`); safe to delete.

## What DisCo is
GNN-free, two stages. (1) Nodes: pre-train a teacher MLP on the labelled nodes; optimise synthetic features (initialised from random real nodes of the class)
with teacher cross-entropy + alpha * class-mean alignment (alpha = `feat_alpha` 100) + beta * anchor loss (beta = `dis_alpha` 2, `anchor` = 1 nearest real
node of the class). (2) Edges: an MLP predictor pre-trained on the REAL graph on [h_v ; max-aggregated neighbour features] (3 negatives per positive) is
applied to all pairs of synthetic nodes (neighbour features = those of the nearest real anchors), symmetrised, thresholded.

## Decisions (all flagged in each result's JSON)
* **Script**: the transductive `LargeScaleCondensing.py` for ALL datasets (the authors ran Reddit with the inductive script; here every method is transductive).
  The adapter executes the part before `__main__` (argparse defaults = the authors' defaults), re-states the `__main__` setup in order and calls the original
  `link_prediction`, `generate_labels_syn`, `get_ini_feat`, `node_condensation`, `edge_construction`. `train_on_syn_graph` (their evaluation GNN) is not run.
* **Budget**: DisCo's `reduction_rate` is a fraction of the labelled nodes PER CLASS (ceil per class, min 1). The adapter keeps that allocation and picks the rate whose
  total is closest to n_syn (`size_mode: match`, default; `rate` = n_syn / #labelled). Achieved can differ from requested by a few nodes (Cora 13/27/81 -> 13/27/81 in
  the tests); both are recorded (`n_syn_requested`, `n_syn_achieved`, `reduction_rate_used`, `class_budget`).
* **Labels**: labelled set = `data.distill_mask`; every other label replaced by 0 before DisCo sees it (tested). The authors' fixed splits are not used. Their `idx_test`
  (console print only) is the first 512 distillation nodes.
* **Features**: the authors' `get_dataset` space: PyG NormalizeFeatures for all, plus StandardScaler on the labelled rows for ogbn-arxiv (new feat_norm mode `row_standard`).
* **Edge threshold delta** (`threshold` kwarg): PROJECT default **0.99 for every dataset** (set 2026-12-29 by the coordinator, not by the authors for the transductive datasets).
  This DEPARTS from the transductive script's default 1.00 (what baseline_comparison.sh runs); 0.99 is the inductive/Reddit script default and in the paper's set. Results carry
  `threshold_departs_from_transductive_script: true` and `script_default_threshold: 1.0`; `--method-kwargs '{"threshold":1.0}'` reproduces the released run.
  Facts behind it: The PAPER recommends {0.9, 0.95, 0.99} (App. E.3; Table 9 compares 0.95 / 0.99 on arxiv 0.5 %) and never mentions 1.00.
  With 1.00 only probabilities that saturate to exactly 1.0 survive: Cora gives 4 / 1 / 15 undirected edges at 0.5/1/3 % (0.99: 4 / 31 / 239; 0.95: 4 / 36 / 285).
* **Edge-predictor epochs** are HARD-CODED in `link_prediction`: arxiv 10000, products 20000, everything else 500 (the inductive script: Reddit 10000, others 30000;
  not selectable without editing the original). Recorded as `edge_predictor_epochs`. `condensing_loop`: 1500 (cora, arxiv, others borrowed), 2500 (products, reddit).
* **Hyper-parameters**: authors' argparse defaults for everything else; datasets the authors did not run (citeseer, pubmed, photo, computers, cs, physics, flickr) are `borrowed`, `hparams_tuned: null`.
  The teacher MLP is 3-layer on `cora` and 4-layer elsewhere (original branch on the dataset name).
* **Caches**: the original saves by (dataset, seed[, rate]) only. Each run gets its own root keyed by dataset, seed, node mode, distillation-set hash, hash of the REAL edges given
  (so `--lp-remove-edges` never reuses a predictor trained on other edges), feature mode and all hyper-parameters except rate/threshold. Predictor + teacher are reused across ratios and
  thresholds; RNGs are re-seeded before each stage, so a result never depends on what was cached (tested).
* **Glue**: `torch_sparse.SparseTensor` + `MessagePassing('max')` of link_prediction are replaced by `glue.SparseAdj / MaxAggregator` (same max aggregation, chunked over edges; tested against
  PyG `scatter`); on CPU runs `.cuda()` is a no-op (`glue.cpu_cuda_shim`). torch_sparse / torch_scatter / ogb / deeprobust / torchvision are stubbed (never used on our path).
* **Output**: the authors' diagonal (weight 1) is dropped in `to_pyg`; edge weights = probabilities >= delta, symmetric, `edge_weight_is_normalized: false` (their GCN normalisation is done by our evaluators).
* **Memory**: `edge_construction` allocates a dense n_syn x n_syn float32 matrix on the host (peak ~3x per the code: `adj+adj.T`, `/2`). Guard: the run is refused ONLY when that matrix alone exceeds the RAM
  available (min of MemTotal and the cgroup limit): status OOM, `oom_type: PredictedMemoryError`, message "PREDICTED by our guard". Estimate/RAM stored in `memory_guard`. ogbn-products 3 % (~73k nodes, ~21 GB)
  is the case to watch; a real kill (-9) is recorded by the runner.
* **GPU placement (found on the first Kaggle run)**: the original's `edge_construction` keeps its dense matrix on the host and indexes it with `.cuda()` indices; current PyTorch refuses
  ("indices should be either on cpu ..."). During that call only, `glue.int64_stays_on_cpu` leaves int64 tensors on the CPU. `tests/fakegpu.py` emulates CUDA's device rules on a CPU box
  (reproduces the error, passes with the fix, equals the CPU result); it cannot find memory or kernel problems.
* **Predictor cache safety**: the original saves the predictor during training, so a killed run leaves a half-trained file. A file counts as finished only if `pge_complete.json` exists or the
  teacher (a later stage) exists; otherwise it is deleted and retrained (`cache_hit.edge_predictor_restarted_incomplete`). Caches written before the marker existed are reused when the teacher is there.
## Reported, not fixed
Default threshold 1.00 (above); hard-coded epochs; the paper's Table 7 / README mention `reduction_rate` as a fraction of labelled nodes while the paper text for products says 0.25/0.5/1 % of the label
rate but the script uses 0.005/0.01/0.1; CUDA_LAUNCH_BLOCKING=1 is set by the scripts (we undo it after loading, results unaffected).
## Results so far (Cora, seed 0, 3 eval seeds, CPU; NOT the authors' protocol)
NC at threshold 1.00 (edgeless-ish): 1 %: GCN .409 / GAT .592 / GIN .846; 3 %: .512 / .616 / .827. At 0.99: 1 %: .445/.520/.782; 3 %: .649/.520/.649. At 0.95: 3 %: .618/.535/.599.
GCN is under-trained by the shared 200-epoch protocol on these small row-normalised features (3 %, thr 0.99: 1000 epochs -> .678, best epoch ~700-840). GW-CCA S2 (3 %, 0.99) .258 vs scrambled-edges -0.03, coarsening .38.
NOT tested: GPU, any dataset other than Cora, the big datasets.
