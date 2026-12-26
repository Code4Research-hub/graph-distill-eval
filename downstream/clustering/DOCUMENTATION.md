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
`configs.py`: authors' values are read from `original_diffclus/configs/hpo_best_params.py` (cora, citeseer, pubmed, photo, computers, cs, physics).
Budget: 1000 + 500 optimiser steps, 2 layers (`scripts/run.py` defaults). Caveats stored in each result: the tuned values were tuned on full real
graphs, not on distilled graphs; physics and pubmed share four identical values (momentum, drop_edge_p_2, drop_feat_p_2, coassign_floor_mult),
which the authors' file says was never confirmed (kept as given).

### Extrapolated settings for flickr, ogbn-arxiv, reddit, ogbn-products (rule fixed 2026-12-26, before any score on them; no tuning)
Shashwat's rule: no tuning; because the big graphs are trained on ~20k-node mini-batches, use values extrapolated from the tuned graphs of that
size. Implemented as: base group {pubmed 19.7k, computers 13.8k, cs 18.3k, physics 34.5k nodes}; each key = the median of the DISTINCT values of
the group (the pubmed/physics tie counts once), integer keys rounded. Result (identical for the four datasets and for original AND distilled
graphs): hidden 128, ppr_hops 5, knn_k 20, ppr_alpha 0.243, temp 0.287, momentum 0.941, neighbor_weight 0.234, coassign_floor_mult 1.58,
lr_p1 3.9e-4, lr_p2 2.5e-3, drop_edge 0.22 / 0.49, drop_feat 0.31 / 0.20. Results carry `config_source = extrapolated:median(...)`,
`config_tuned = false`, `config_extrapolated = true`.
Not adjusted, and a known guess: the number of clusters (40/41/47 vs at most 15 in the tuned graphs). `coassign_floor_mult` already works relative to
1/K; `temp` has no principled rescaling. Training length is kept at 1000 + 500 optimiser steps (one step = one batch), so a node is seen
steps x batch/N times: arxiv ~118 passes, flickr ~224, reddit ~86, products ~8 (the weakest case, flagged).
**Out of date:** any clustering result on these four datasets saved before 2026-12-26 used the old single-donor values (flickr: pubmed; the
others: physics; `config_source = borrowed:*`); rerun them. Nothing else changes (the seven tuned datasets are untouched).

## Mini-batch training for the full-graph baseline (`--task clustering --full`, big datasets only)
Distilled graphs keep the original full-batch trainer. For the REAL graph of flickr / ogbn-arxiv / reddit / ogbn-products (`minibatch="auto"`;
`"on"` forces it on any dataset, `"off"` disables it) `minibatch.py` trains on partition mini-batches (Cluster-GCN, stochastic multiple partitions):
METIS (`pip install pymetis`; cached under `partitions/`) splits the graph into parts of batch_nodes / parts_per_batch nodes (default 20,000 / 4 =
5,000), each step takes q random parts (a shuffled pass over all parts, so every node is used once per pass), and the batch is the SUBGRAPH INDUCED
by their union. Both phases then run unchanged on the batch as if it were a small full graph: augmentations, the authors' EXACT candidate pool
(batch <= 20k, their own exact/approximate threshold), dual gates, diversity and smoothing terms. Cluster centres are initialised by KMeans on the
embeddings of ALL nodes (memory-light inference, `common/lightgnn.py`), and the final embedding of all nodes + KMeans is the task's usual one.
KMeans is fitted on a seeded random subsample above `kmeans_max_fit` (300k nodes; only ogbn-products) and the rest assigned to the nearest centre
(`kmeans_fit_rows` in the result).
Why this and not neighbour sampling or random node batches: Phase 2 needs a node, its neighbours and its candidate partners in one batch, and
the gates use per-node similarity statistics over the candidates; METIS parts keep neighbourhoods together (Cora: ~80 % of edges stay inside 8 parts, a
random split keeps ~1/8), sampled batches mostly would not. Dink-Net (ICML 2023), the scalable deep-graph-clustering reference, trains on
shuffled node mini-batches, but its losses are batch-local by construction. Cluster-GCN itself was not tuned for this method.
Reported under `minibatch`: scheme, n_parts, parts per batch, intra-part edge fraction, mean batch nodes/edges/pool edges, steps, passes over the nodes,
seconds per phase, `tuned_for_this_batching: false`. What differs from full-batch (and cannot be removed): BatchNorm, gate and pool statistics are per batch, and
edges between parts that are never in the same batch are not used in training (they are used at inference).
Needs `pip install pymetis` (CGC separately needs faiss-cpu).

### Edge budget per batch (added 2026-12-26 after a Reddit CUDA OOM)
A batch of ~20k nodes is cheap on sparse graphs but not on Reddit (avg degree ~250 after METIS parts are unioned): GNN memory is ~ edges x hidden (4.16 GiB
= 8.7M edges x 128 x 4 B). `max_batch_edges` (default 1.5M, `None` = off) trims a batch whose induced subgraph is over budget by putting the later half of its
parts back at the front of the queue and rebuilding; each part is still visited once per pass, but batches get smaller (fewer nodes per step, so
fewer passes over the nodes than the numbers above on Reddit). Reported: `max_batch_edges_seen`, `batches_trimmed`, `mean_batch_nodes`, `passes_over_nodes_*`.
A single part above the budget cannot be split and is used as is (seen in `max_batch_edges_seen`). Lower it (e.g. `{"max_batch_edges": 800000}`) if a T4 still runs out.
