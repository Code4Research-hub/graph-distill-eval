# GDEM: Graph Distillation with Eigenbasis Matching

Liu, Bo, Shi. ICML 2024. arXiv 2310.09202. Code: github.com/liuyang-tian/GDEM. Paper in project files.

## Idea
Spectral, GNN-free distillation. Instead of matching gradients/trajectories of a GNN (GCond, SFGC, SGDD), match the
**eigenbasis** of the real graph Laplacian. Learn synthetic features X' (N'xd) and eigenvectors U' (N'xK) so that
the subspace covariance of (U', X') matches that of the K selected real eigenvectors, plus a class-discrimination term
and an orthogonality regularizer: `L = alpha*L_eigenbasis + beta*L_discrimination + gamma*L_orthogonal`.
Eigenvalues are NOT learned: they are taken from the real graph (K1 = ceil(K*ratio) smallest, K2 = K-K1 largest).
Synthetic graph: `A' = I - U' diag(lambda) U'^T` (dense, weighted, already normalized).

## Pipeline (original scripts -> our adapter)
1. preprocess.py: largest connected component, full spectral decomposition of the normalized Laplacian
   (dense `eigh` for small graphs; `eigsh` k=1000 smallest + 1000 largest for ogbn-arxiv/flickr/reddit/twitch-gamer).
   Cached under `<work_dir>/data/<dataset>/`. Graph-only, reused across ratios and seeds.
2. feat_init.py: train an MLP on real train nodes, initialize X' by optimizing features against that MLP.
3. distill.py: alternate updates of U' (e1 steps) and X' (e2 steps).
4. (original also evaluates a GNN on the result at the end of training. We skip that: evaluation is separate.)

## Input / output
- Input: our PyG Data -> original `Transd2Ind` (induced train/val/test subgraphs + full graph). Needs CUDA (hard-coded).
- Feature preprocessing replicated from original: row-normalize (Planetoid-style) or StandardScaler on train rows
  (flickr, reddit, ogbn-arxiv, and, by our default, ogbn-products). Override with `feature_norm`.
- Output PyG Data: `x`, `y`, `edge_index` (fully dense, N'^2 edges), `edge_weight` (= A', already normalized, do NOT
  renormalize; flag `edge_weight_is_normalized=True`), plus `eigenvals_syn`, `eigenvecs_syn`, `method_hparams`.

## Ratio definition
`reduction_rate r`: `n_syn = int(r * #labeled train nodes)`. Fraction of the TRAIN set, not the whole graph
(arxiv r=0.01 -> 909 nodes, ~1% of the 90,941 train nodes). Per-class counts follow the train label distribution.
Native ratios: citeseer/pubmed {0.25, 0.5, 1.0}; arxiv/flickr {0.001, 0.005, 0.01}; reddit {0.0005, 0.001, 0.005}.
Do not confuse with the hyperparameter `ratio` (K1/K).

## Hyperparameters
Tuned per (dataset, r) in config_distill.json and per dataset in config_init.json. For untuned pairs the adapter
**borrows** from a donor dataset (cora->citeseer, photo/computers/cs/physics->pubmed, ogbn-products->ogbn-arxiv; the
donor's nearest ratio on a log scale), sets eigen_k = n_syn (true for every tuned config) and marks the run untuned:
`meta.hparams_tuned=False`, `meta.hparams_source="borrowed:<donor-key>"`. Override with
`--method-kwargs '{"donor":"citeseer"}'` or `'{"hparams":{"distill":{...},"init":{...}}}'`.

## Spectrum
Original: full `eigh` on the LCC for small graphs; truncated `eigsh` (1000 smallest + 1000 largest eigenpairs, tol 1e-5)
only for ogbn-arxiv, flickr, reddit, twitch-gamer. Ours: truncated spectrum for those AND for any graph whose LCC has
more than 20,000 nodes (`FULL_EIGH_MAX_N`, kwarg `max_full_n`), same procedure and cache files. Recorded in
`meta.spectrum`. Caveat: truncated K=1000+1000 can be smaller than eigen_k for big n_syn; the original has the same limit.

## Cost and failure modes (relevant for the CPU-bound / scalable angle)
Full eigendecomposition is O(N^3) (paper: O(KN^2) with partial decomposition), needs the dense Laplacian for small
graphs: truncated spectrum now covers Physics and ogbn-products, but the LCC step (networkx) and eigsh can still OOM on products (2.4M nodes); `networkx` LCC on Reddit
(114M edges) is also memory-heavy. These are reported as OOM, not worked around. Distillation itself is cheap
(O(KN'^2 + KN'd)).

## Deviations from running the original scripts (glue only, original files untouched)
- data via our loader; seed via our `--seed` (original: seed 15, 10 runs per process, we do one run per call)
- final GNN/MLP evaluation inside `GraphAgent.train()` skipped via subclass override of `test_with_val`
- feat_init.py/distill.py are scripts (`parse_args([])`, gpu 1): their class definitions are executed, their script
  body is re-implemented in `adapter.py`
- shared GNN: not needed, GDEM has no GNN in the distillation loop
