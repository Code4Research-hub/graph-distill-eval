# ClustGDD (KDD 2025) in the pipeline

Paper arXiv 2505.20807; code HKBU-LAGAS/ClustGDD @ 60825c5 (byte-identical in `original/`). `--method clustgdd`. Needs networkx and matplotlib (imported by the original's utils; on Kaggle already) and sklearn; nothing else (ogb/torch_sparse/torch_scatter are stubbed, never called).

## What runs
Transductive agent for ALL datasets (the inductive agent imports `KDD2025_ClustGDD.utils_clustgdd`, a path absent from the repo). Order of `ClustGDD.train()` without its evaluation GNNs: `pretrained_clustering` (propagate, MLP, k-means of logits over all nodes) -> `graph_sparse` (attaw) -> `graph_compress` -> `graph_refusion`. The output graph is the compressed adjacency P^T A_norm P (zero diagonal, weights kept, `edge_weight_is_normalized=False`). It is dense: an edge wherever any real edge joins two clusters (Cora 1%: 190 edges of 351 possible), recorded as `edge_density`.

## Choices that are ours
- **Budget**: n_syn = int(r*N); `reduction_rate = (n_syn+0.5)/#train` so the original `int(#train*rate)` gives exactly n_syn clusters. The authors' rates are fractions of TRAINING nodes (Cora 35/70/140 nodes = 1.3/2.6/5.2% of all nodes); ours are 13/27/81.
- **Labels**: only `distill_mask` labels are visible (tested). The original needs validation labels twice (MLP epoch, refinement epoch), so the labelled nodes are split class-stratified into train/validation, `val_frac` default 0.2 (kwarg), seeded by the distillation-set hash. Validation labels thus influence the output (as in the original). `idx_test` (console print only) = the validation nodes.
- **Hyperparameters**: the authors' scripts at the row whose native size is closest to n_syn (log distance); `tuned` only within 10%, else `borrowed`. Rows exist for cora, citeseer, ogbn-arxiv (main_transduct.sh) and flickr, reddit (main_induct.sh, used with the transductive agent). Pubmed, photo, computers, cs, physics, ogbn-products have no row: argparse defaults of the training script, flagged. `hparams={...}` kwarg overrides. Cora 0.5/1/3% -> rows rr=0.25/0.25/0.5 (35/35/70 native), so all three are borrowed (13 and 27 nodes are 2.7x and 1.3x smaller than 35; 81 is within 16% of 70).
- **Features**: the authors' spaces (Planetoid row-normalised; arxiv row-normalised + StandardScaler on train rows; flickr/reddit StandardScaler on train rows); borrowed `row` for pubmed/photo/computers/cs/physics, `row_standard` for products.
- k-means has no seed in the original: numpy/torch/random are seeded per run (same seed = same graph, tested).

## Reported, not fixed
- Paper Table 6 gamma differs from the scripts' `--predcoe` (Cora paper 7.0 vs script 1.0); the scripts are used.
- `graph_compress` builds `np.eye(n_syn)[labels]`, a dense float64 N x n_syn matrix (Reddit 3%: ~13 GB; ogbn-products 0.5%: ~235 GB). `attaw` gathers E x C float32 on the host and keeps one sparsified graph per class on the GPU (41 for Reddit; may not fit a T4).
- Guard: only when ONE such matrix alone exceeds the RAM (`PredictedMemoryError`, estimates in `memory_guard`); anything else really runs and a kill (-9) or CUDA OOM is recorded as OOM.
- Link prediction: A' comes from the full normalised real adjacency, so LP leaks unless `--lp-remove-edges`.

## Cora (one distillation seed, 3 eval seeds, borrowed settings)
NC GCN/GAT/GIN at 0.5/1/3%: .832/.466/.614, .847/.566/.772, .846/.672/.657 (full-graph GCN .870). Edges 66/190/750. GAT is weak on these dense, tiny-weight graphs (weights 1e-6..1e-2 before our evaluators' normalisation).
Untested: GPU (a fake-GPU CPU test passes), every dataset but Cora.
