# Node clustering: DiffClus

Method: DiffClus (Panigrahi et al., CODS YRS 2026), the user's own method. Original code is in `original_diffclus/`
(byte-for-byte, original layout; see `_PROVENANCE.md`). It replaces Dink-Net, which was removed.

## What it does (original)
Encoder: GCN + BatchNorm + PReLU (2 layers). Phase 1: BYOL (online/target encoders, predictor, two augmented views).
Centres initialised by KMeans on the Phase-1 embeddings. Phase 2: dual-gated positive pairs from a diffusion candidate pool
(gate 1 adaptive similarity, gate 2 co-assignment) + centre diversity + neighbour smoothing of the soft assignment.
Final step: KMeans on the final embeddings. No label is used for training or selection; last epoch.

## Protocol here
* Train on the given graph (distilled graph, or the real graph for `--full`), per eval seed.
* Embed the REAL graph with the trained encoder. **Primary**: KMeans(n_init=10) on all real-node embeddings (the original's last
  step), scored on the held-out nodes. **Secondary** (`scores_centre`): nearest learned centre (transfers the centres learned on
  the distilled graph). Both reported; ACC/NMI/ARI/macro-F1 (Hungarian) on held-out nodes, modularity on the whole real graph.
* `node_mode=all` is refused (leaky) unless `--allow-leaky`.

## Glue that is NOT in the original (all in `adapter.py`)
1. `train_model` restates `train_diffclus` step by step because the original returns only embeddings, not the trained model.
   Without edge weights it is bit-identical in Phase 1 and identical to the original within the original's own run-to-run noise
   in Phase 2 (tested; index_add_/sparse ops are not bit-reproducible on CPU even in the original).
2. Edge weights (GDEM gives a dense, weighted, already-normalized adjacency, possibly with negative weights). The original passes only
   `edge_index`. Carried through: encoder (`GCNConv(normalize=False)` when the weights are already normalized, else GCN
   normalization with the weights), Phase-1 edge dropout (kept edges keep their weights), pool diffusion (the operator itself if
   normalized, else D^-1(A_w+I)), and the smoothing loss (weighted neighbour sum and weighted degree). Negative sums are clamped by the
   original's own `clamp(min=1e-8)`. This is a literal weighted version, not something the authors validated: the share of negative
   weights is stored (`neg_weight_frac`). The KNN part of the pool and all gates are the original functions.
3. `knn_k` is capped at n-1 (the original `topk` crashes otherwise; Cora at 0.5% has 13 nodes vs knn_k=20). Stored as
   `pool_info.knn_k_effective / knn_k_capped`.
4. Pool: `auto` = exact (O(n^2)) up to 20k training nodes, the authors' approximate pool above (README says so for Physics and beyond).
   Weights are ignored by the approximate pool's structural candidate search.

## Config
`configs.py`: authors' values are read from `original_diffclus/configs/hpo_best_params.py` (cora, citeseer, pubmed, photo, computers,
cs, physics); Flickr borrows pubmed, ogbn-arxiv / Reddit / ogbn-products borrow physics (a guess; flagged `config_tuned=False`).
Budget: 1000 + 500 epochs, 2 layers (`scripts/run.py` defaults). Caveats stored in each result: the tuned values were tuned on full real graphs,
not on distilled graphs; physics and pubmed share four identical values (momentum, drop_edge_p_2, drop_feat_p_2, coassign_floor_mult), which the authors'
file says was never confirmed (kept as given).

## Paper vs code (not resolved here; the code is followed)
Paper: target encoder starts as a copy of the online encoder and the momentum grows toward 1. Code: the target is re-initialised
(`reset_parameters`) and `train.py` uses a constant momentum. Needs the authors' (the user's) decision.

## Known limits
Full-batch: large graphs (Reddit, ogbn-products) will OOM and are reported as OOM. GAT/GIN-style edge-weight handling is not an issue
here (GCN only). 5 eval seeds x 1500 steps per graph; `--task-kwargs '{"epochs_p1":100}'` for quick checks.
