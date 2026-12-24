# GNN-free graph score (`--task gwcca`) — optional scoring step

Scores a saved distilled graph (A_s, X_s) against the real graph with the GW-CCA evaluator (S1 trace score, S2 chance-corrected subspace
score). No labels, no GNN, CPU only. The definition is `original_gwcca/gwcca.py`, copied verbatim (see `_PROVENANCE.md`); nothing in the
distillation methods or in NC / clustering / link prediction depends on it.

    python evaluate.py --task gwcca --dataset cora --method gcgp --ratio 0.01 --seed 0 [--eval-seeds 5] [--task-kwargs '{"ds":[4,8]}']

Config (`GwccaConfig`): k=32 PCA directions of the real features, d in (4, 8), `n_ref_seeds` (= `--eval-seeds`, default 5), `min_nodes`=27,
`coarsening` (on; skipped with a note if N·n_syn > 2e9).

## What is reported (json under results/gwcca/)
For every scored graph variant: S1 and S2 at each d, and beside them, for the SAME node count, mean ± std over seeds of
`scrambled_edges` (edge entries permuted, same density and weight multiset), `shuffled_features` (rows permuted), `no_edges` (= 0),
`random_induced` (n random real nodes, induced subgraph), `coarsening` (n KMeans clusters, cluster-mean features, aggregated edges), plus
`beats_reference_mean`. Raw S2 is NOT comparable across datasets or sizes; read it against the references. Graph statistics (directed,
negative weights, density), the real graph's gap sigma_d − sigma_{d+1} and `notes` are stored.

## Faithfulness rules (flagged, never silently changed)
1. **Feature space.** The real features go through the transform stored with the distilled graph (`feat_norm`; same call as the NC task:
   standardisation or row normalisation, optional `gcf_hops`), then the evaluator's own PCA. GCGP graphs live in the standardised space
   (X_s std ≈ 0.39; the score ignores global scale). GDEM graphs carry the real graph's row/standard transform. A graph without `feat_norm`
   falls back to `default_mode` and says so (`feat_norm_source`). A feature-dimension mismatch is an EvalError.
2. **Direction.** The score aggregates row i over A[i, j]. Distilled graphs store messages src→dst, so A[dst, src] = w (GCGP's own propagation
   direction). A directed edge set (asymmetry beyond 1e-5 relative) is scored natively (`native`) and as max(A, Aᵀ) (`symmetrised_max`).
3. **Weights.** The score row-normalises A, so negative weights have no meaning there. If a graph has negative off-diagonal weights,
   `native` is NOT produced; a separately labelled `clipped_at_0` variant (negatives = 0, a different graph) is scored instead and the note says
   how many entries were cut. GDEM's dense A' = I − U diag(λ) Uᵀ is expected to hit this (≈46% negative off-diagonal entries on a random
   test matrix of that form; NOT yet seen on a real GDEM output, which needs a GPU). The diagonal is ignored by the score.
4. **Size.** n_syn < 27 → `small_graph_unreliable: true` (the evaluator's tests found 13 nodes unreliable).
5. The real graph is `real.edge_index` (the train-edge graph if `--lp-remove-edges`), unweighted, all nodes; labels are never used.

## Check on Cora, GCGP 1%, seeds 0/1/2 (standardised, 27 nodes, S2 at d=4; native / symmetrised_max; references from the same run)
GCGP: 0.053 / −0.024 (seed 0), −0.028 / 0.037 (seed 1), 0.035 / 0.134 (seed 2). References: scrambled edges 0.01–0.09, shuffled
features 0.01–0.09, random induced nodes 0.041, coarsening 0.334. So on this metric the GCGP graphs are indistinguishable from their own
scrambled/shuffled versions and far below coarsening. One run per seed, 5 reference seeds; not a verdict on the metric or on GCGP.
