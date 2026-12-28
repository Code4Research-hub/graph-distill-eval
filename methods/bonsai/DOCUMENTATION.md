# Bonsai (Gupta et al., ICLR 2025) — adapter notes

Original code (idea-iitd/Bonsai @ 85ff7f7) is in `original/`, byte-identical (`_PROVENANCE.md`). Selected pieces only (no baselines/mag240m).
Run: `python distill.py --dataset cora --method bonsai --ratio 0.01 [--method-kwargs '{"budget":"bytes"}']`.

## What Bonsai is
Gradient-free, selects REAL nodes: parameter-free WL embeddings of every labelled node's computation tree -> decision-tree column selection ->
WL distance -> reverse-kNN (k=5) -> CELF max-coverage ordering -> add exemplar ego-networks while a BYTE budget lasts -> PPR prune -> class-proportion match.
The output keeps the real features (only the columns the tree used) and the real edges inside the selected ego networks.

## The budget decision (the one real choice)
Bonsai's `target_size_frac` is a fraction of BYTES: size_full = (N*F*c + 2E)*2 (c=1 int, 2 float features, ALL F columns); a selected node costs only its
non-zero feature entries. On sparse bag-of-words graphs a 1 % byte budget buys about 2,700 of Cora's 2,708 nodes, not 27 (measured: `budget="bytes"`,
r=0.01 -> 2,683 nodes, 5,175 edges). The project rule (same n_syn = int(r*N) for all methods) therefore cannot use the native number.
* `budget="nodes"` (DEFAULT, main table): the adapter searches `target_size_frac` (bisection on the ORIGINAL ogsize function, then a short +-10 % walk on the
  final count, because the class-proportion step changes it) and keeps the run whose final node count is closest to n_syn. Algorithm unchanged; only its
  input budget is chosen. Requested vs achieved is in `n_syn_requested / n_syn_achieved` and `search_trials`. Cora: 13->13, 27->26, 81->78.
* `budget="bytes"`: r IS Bonsai's own fraction; reference only, not comparable in size.
Reported bytes beside results are ours (features+edges of the stored graph); labels separate.

## PPR sparsification (how it interacts with the budget)
The released code: (1) ogsize = nodes of the exemplar union at the 1x budget; (2) re-select at 10x budget; (3) personalised PageRank on the union, delete the
lowest-ranked nodes until ogsize remain; (4) `match_distribution` (class proportions +-1 %), which can add/remove a few nodes. The paper describes iterative
knee-point pruning with refill; the code does one pass. We run the code. Final count ~ ogsize, never exact.

## Glue / assumptions (all flagged)
* train = distillation nodes; held-out labels are zeroed before Bonsai sees them (tested). The authors' 56/24/20 split is not used.
* Held-out nodes can sit in ego networks as neighbours: features/edges present, label absent. `loss_mask` marks the labelled nodes; the NC evaluator trains
  its loss only on them (Bonsai's own protocol: loss on `target` nodes). Clustering/LP/GW-CCA use all nodes; `y` of unlabelled nodes is a 0 placeholder.
* Features: raw (or standard, stats of all rows, for flickr/arxiv/reddit as the authors); `feat_norm["cols"]` = the selected columns; evaluators project the real graph the same way (common/features.py, gwcca dimension check).
* dtype/branch for datasets the authors never ran (photo, computers, cs, physics -> int/binary; ogbn-products -> float/dense) is borrowed. `pubmed`: the code tests
  the spelling "PubMed", so lowercase pubmed takes the binary branch with float row-sums as costs; we keep that and record it.
* torch_sparse is shimmed (20 lines) only if missing; tensorboardX/tqdm stubbed. No hyper-parameter tuning (k=5, m=0.9 as released).
* Sampling: the authors give NO per-dataset `frac_to_sample` (README: "doesn't perform sampling by default"; one commented-out example `0.05` in main.py; the paper only describes the sampling lemma and a sensitivity plot). So the authors' setting is no sampling, which is our default; a sampled run is a separate labelled variant (`rknn_sample_frac`).
* `repr_to_dist` is O(n_train^2): the adapter refuses (status OOM, oom_type `PredictedMemoryError`, message starts "PREDICTED by our guard") only when that matrix ALONE exceeds the RAM available (min of MemTotal and the cgroup limit); otherwise the original really runs, and a failed allocation is a plain `MemoryError` (message "HIT: ..."); a kill (-9) is recorded by the runner. Every graph's JSON stores `memory_guard` (shape, bytes estimate, RAM, outcome). Other memory in the ORIGINAL (not changed): `compute_wl_representations` converts the whole N x N adjacency to LIL (Python lists; tens of GB for Reddit/products), `build_neighborhood_dict_sparse` is a dict of Python lists over all edges, the decision tree copies the N_train x F WL matrix, `pairwise_distances` peaks ~2.2x the matrix. These are not predicted, only observed.
* Small budgets: node counts are noisy (n_syn 13 gives 7-13 across the search); the PPR step can leave a class absent -> `classes_missing`.
## Upstream quirks (reported, not fixed)
Paper vs code PPR step; None dtype crash outside 5 datasets; "PubMed" spelling; StandardScaler fit on all columns but applied after column selection (our
version applies the same statistics per column); full pairwise distances; Python loop in match_distribution.
## Results so far (Cora, seed 0, 3 eval seeds, CPU)
NC GCN/GAT/GIN: 0.5 % (13 nodes) .433/.452/.477; 1 % (26) .522/.536/.516; 3 % (78) .618/.577/.596. LP (leaky) AUC .860 at 1 %. GW-CCA S2 .132 (refs: scrambled .066, coarsening .249; n<27 unreliable).
NOT tested: GPU, the large datasets, flickr/reddit/arxiv ratios, pubmed upward.

## Runner
`python kaggle/run_all.py bonsai` (or `GDE_METHOD=bonsai`). Default pass: all datasets, unsampled (OOM reported). Then a separate labelled pass `[sampled]` (rknn_sample_frac=0.05) for flickr, ogbn-arxiv, reddit, ogbn-products in `distilled_bonsai_sampled/`, `results_bonsai_sampled/`, `results_gat_bonsai_sampled/`; it never touches the default folders.
A third labelled pass `[bytes]` runs Bonsai's ORIGINAL byte budget on all 11 datasets (`distilled_bonsai_bytes/`, `results_bonsai_bytes/`), unsampled; the summary shows the node count obtained.
