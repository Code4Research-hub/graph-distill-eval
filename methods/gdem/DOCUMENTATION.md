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
- Output PyG Data: `x`, `y`, `edge_index` (fully dense, N'^2 edges), `edge_weight` (= A', already normalized, do NOT
  renormalize; flag `edge_weight_is_normalized=True`), plus `eigenvals_syn`, `eigenvecs_syn`, `method_hparams`.

## Ratio definition (project-wide, changed)
`ratio r = n_syn / N`, a fraction of ALL nodes: `n_syn = int(r * N)`. Distillation uses every node and label; there are no
train/val/test splits (loader default `split="none"`; splits return only for downstream tasks). GDEM's original
`reduction_rate` was a fraction of the labeled train set; with train := all nodes the two coincide, so the adapter passes
`reduction_rate = r`. Metadata records `native_ratio` and, where the public train size is known, `native_equiv_train_ratio`
(= n_syn / public train size, i.e. the rate the original paper would have used). Per-class counts follow the label
distribution (max(int(r*n_c),1), remainder to the largest class).
GDEM's paper settings in the new definition (`--all-ratios`): citeseer 0.00917/0.01819/0.03622, pubmed 0.00079/0.00155/0.00307,
arxiv 0.00053/0.00268/0.00537, flickr 0.00050/0.00250/0.00500, reddit 0.00033/0.00066/0.00329.
Do not confuse with GDEM's hyperparameter `ratio` (K1/K).
Two glue details forced by "train = all nodes": the original `idx_lcc.index(i)` loop is quadratic, so a dict-backed list is
passed in (same result); feat_init's MLP still needs a selection set for its best epoch, so a seeded random 10% of nodes is
used (overlaps train, never used for evaluation).
Memory note: the eigenbasis loss is O(K * d^2) with K ~ n_syn, so a common ratio of ~1% on high-dimensional graphs
(CiteSeer d=3703, CS d=6805, Physics d=8415) will OOM; that is reported, not worked around.

## Hyperparameters
Original configs are keyed by the old (train-fraction) rate, so they are matched by synthetic size: the tuned config of the
same dataset with the closest `n_syn` (log scale) is used and flagged `hparams_tuned=True` only if within 10% of its n_syn;
otherwise it is borrowed and flagged untuned (`hparams_source="borrowed:<key>"`). Datasets with no tuned config use a donor
(cora->citeseer, photo/computers/cs/physics->pubmed, ogbn-products->ogbn-arxiv; override `donor`). `eigen_k` is set to
`n_syn` (true for every tuned config) and clamped to the available spectrum (`eigen_k_used`). Override fully with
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
