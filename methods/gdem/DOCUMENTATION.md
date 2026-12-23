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
- Input: our PyG Data (no masks) -> original `Transd2Ind`. Needs CUDA (hard-coded).
- Feature preprocessing replicated from original: row-normalize (Planetoid-style) or StandardScaler on all rows
  (flickr, reddit, ogbn-arxiv, and, by our default, ogbn-products). Override with `feature_norm`.
- Output PyG Data: `x`, `y`, `edge_index` (fully dense: N'^2 entries; counted as N'(N'+1)/2 undirected pairs of 12 bytes in the budget), `edge_weight` (= A', already normalized, do NOT
  renormalize; flag `edge_weight_is_normalized=True`), plus `eigenvals_syn`, `eigenvecs_syn`, `method_hparams`.

## Ratio definition (project-wide)
`ratio r = n_syn / N`, a fraction of ALL N nodes: `n_syn = int(r * N)`, in every node mode. Which nodes' labels
distillation may use is set by `--node-mode` (default `heldout`): `heldout` = a fixed class-stratified seeded 20% (guess)
never used; `all`; `split` = public train split (val+test held out). Structure and features of all nodes stay visible
(transductive, like the original: the Laplacian spectrum is of the full graph). GDEM's original rate is a fraction of its
labeled set, so the adapter passes `native = (n_syn+0.5)/|labeled|` (recorded as `native_ratio`; `native_equiv_train_ratio`
= n_syn / public train size). If n_syn exceeds the labeled count the run returns `NO_CONFIG`.
GDEM's paper settings in the new definition (`--all-ratios`): citeseer 0.00917/0.01819/0.03622, pubmed 0.00079/0.00155/0.00307,
arxiv 0.00053/0.00268/0.00537, flickr 0.00050/0.00250/0.00500, reddit 0.00033/0.00066/0.00329.
Do not confuse with GDEM's hyperparameter `ratio` (K1/K).
Glue details: the original `idx_lcc.index(i)` loop is quadratic with large labeled sets, so a dict-backed list is passed in
(same result); feat_init's MLP needs a selection set for its best epoch: public val in `split` mode, else a seeded random 10% of
the distillation nodes (never held-out nodes).
Memory note: the eigenbasis loss is O(K * d^2) with K ~ n_syn, so a common ratio of ~1% on high-dimensional graphs
(CiteSeer d=3703, CS d=6805, Physics d=8415) will OOM; that is reported, not worked around.

## Hyperparameters
Original configs are keyed by the old (train-fraction) rate, so they are matched by synthetic size: the tuned config of the
same dataset with the closest `n_syn` (log scale) is used and flagged `hparams_tuned=True` only if within 10% of its n_syn;
otherwise it is borrowed and flagged untuned (`hparams_source="borrowed:<key>"`). Datasets with no tuned config use a donor
(cora->citeseer, photo/computers/cs/physics->pubmed, ogbn-products->ogbn-arxiv; override `donor`). `eigen_k` is set to
`n_syn` (true for every tuned config) and clamped to the available spectrum (`eigen_k_used`). In the project grid (0.5% / 1% / 3%) exactly three runs are tuned (`hparams_tuned=True`): CiteSeer 1% (33 vs 30 nodes, right at the 10% limit), Flickr 0.5% (446 vs 446), ogbn-arxiv 0.5% (846 vs 909). Every other run is borrowed/untuned (CiteSeer, PubMed, Flickr, arXiv and Reddit runs still use the tuned feature-init config, only the distillation config is borrowed). Override fully with
`--method-kwargs '{"hparams":{"distill":{...},"init":{...}}}'`.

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
