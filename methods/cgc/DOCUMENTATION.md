# CGC — Class-partitioned Graph Condensation (Gao et al., WWW 2025)
Original code: `original/` (XYGaoG/CGC commit 08ff04d, unmodified; the uploaded files were checked byte-identical). Variant run: graph
generation (`generate_adj=1`). CGC-X (identity adjacency) is structure-free and out of scope. Needs `faiss` (`pip install faiss-cpu`).
Training-free and CPU-only: Cora takes about 3 s, Citeseer 13 s, PubMed 5 to 44 s on 4 cores.

## Pipeline (all steps are the authors' functions)
propagate H0..H2 with the symmetric-normalised A (`conv_graph_multi`) → least-squares classifier on the labelled nodes (`linear_model`) →
confidence scores + augmentation by sampling labelled nodes with class-error weights (`data_assessment`) → per-class spectral clustering
via faiss and confidence-softmax aggregation (`mask_generation_conf`) → cosine similarity > adj_T gives A' (`get_adj`) → closed-form X'
(`get_feature`). Output: x (n_syn x d), binary undirected edge_index, hard labels. No GNN is trained; `y_soft` is absent (hard labels).

## What the adapter decides
* **Labels:** only `distill_mask` labels are used; all other labels are set to 0 before CGC sees them (test: scrambling the held-out
  labels gives bit-identical output). The authors use only the public train labels (Cora 140), so CGC here sees far more labels
  (Cora heldout mode: 2,166) — a different regime from its paper, where augmentation compensates label sparsity.
* **Graph:** all nodes' features and edges (transductive). The authors' Flickr/Reddit setting condenses the train SUB-graph (inductive); not used.
* **Budget:** n_syn = int(r·N) → rate n_syn/#distill nodes → original `generate_labels_syn` with dataset_name `generic`. Cora 1%: classes get
  [3,2,4,10,4,3,1] (class order 0..6): classes are sorted by count and the LARGEST class takes the remainder, so its share can drift from proportional.
  Achieved = requested in every run.
* **Feature space:** the authors' per dataset: raw (Cora, Citeseer, Flickr, Products), StandardScaler fit on train rows (arxiv, Reddit; ours: distill
  nodes). pubmed/photo/computers/cs/physics have no author loader: raw features, flagged `feature_mode_is_authors: false`.
  `feat_norm` is stored, `gcf_hops = 0` (X' is the un-propagated input; A'ᴷX' ≈ H').
* **Hyper-parameters** (adj_T, alpha, tau, aug_ratio): the authors' `hyperpara()` row of the closest native size (log scale) of the same dataset
  (read from the original, not copied); `tuned` only if within 10 %; otherwise `borrowed`. Datasets with no row (pubmed, photo, computers, cs,
  physics, products) get the parser defaults (0.95 / 3 / 10 / 0.55), flagged. At our grid (0.5/1/3 %) NO Cora row is within 10 %.

## Verified against the code and the paper (reported, NOT fixed)
1. **Ratio.** Code: a fraction of the TRAIN nodes through `ratio_transfer`/`hyperpara`, matched by exact float equality. For cora/citeseer/arxiv an
   unlisted ratio makes `ratio_transfer` return None, which crashes later (a test shows it); `hyperpara` silently keeps the parser defaults. For
   other datasets the number passes through. The paper's r = N'/N uses N = all nodes (transductive) or the train sub-graph (inductive). The
   per-class allocation: int(share·rate), minimum 1, the largest class takes the remainder; a class missing from the labelled set is a KeyError
   (we raise a clear error), and a budget below 1 or above the class's embeddings count is reported as NO_CONFIG.
2. **SciPy.** `sp.lil.lil_matrix` still resolves on SciPy 1.18 (deprecated shim), so there is no crash here; its `except` fallback needs
   torch_sparse/`SparseTensor` and would crash if the shim goes away. Self-loops are added only if entry [0,0] is zero: a graph with a self-loop on
   node 0 only would get none elsewhere (a test shows it). Cora/Citeseer/PubMed have none, so no effect today.
3. **Hops.** Paper: H = Â^K X with K = 2 (H' and the closed form use Â'^K, K = 2; Appendix E.3 repeats K = 2). Code: `conv_graph_multi` uses 2 steps for the
   original graph but `get_feature` starts from Â' and multiplies twice more, i.e. Â'³ (a test checks it). So the closed form matches a 3-hop condensed
   encoder. Data augmentation draws from the 1-hop embeddings H1 while the labelled rows use H2; the paper text I could read says "across various hops".
   Mismatch kept as is; whether it matters for results is not measured.
4. **Edges come from a threshold and are nearly absent.** Cora, seed 0: 0.5 % 2 edges (9 of 13 nodes isolated), 1 % 14 edges (14 of 27 isolated), 3 % 17 edges
   (62 of 81 isolated). Citeseer 0.5 %: 0 edges; PubMed 3 %: 10 edges among 591 nodes. With borrowed settings the "structured" output is close to
   structure-free; edge counts are in every json (`graph`, `no_edges`) and gwcca notes graphs with more than half isolated nodes.
5. **Empty clusters.** faiss can leave empty clusters; they would become all-zero rows of the aggregation matrix. `empty_clusters` is recorded (0 in all
   runs so far). A class with fewer (augmented) embeddings than its budget is reported, not repaired.
6. **Dependencies.** faiss is new for Kaggle (`pip install faiss-cpu`). `scr/module.py` also imports gdown, ogb, pandas and several PyG dataset classes
   that condensation does not use; the adapter stubs gdown/ogb if missing and the PyG classes if the installed version lacks them. The authors' pins
   (torch 1.9/1.12, PyG 2.0.3) are not needed: runs on torch 2.8 / PyG 2.8 / SciPy 1.18.
7. Smaller: `data_assessment` and the augmentation use NumPy's global RNG (seeded by the adapter); faiss k-means has a fixed internal seed.

## Check on Cora (seed 0, heldout 0.2, GCN/GAT/GIN, 3 init seeds, 200 epochs; borrowed settings)
| r | nodes | edges | GCN | GAT | GIN |
|---|---|---|---|---|---|
| 0.5 % | 13 | 2 | 0.851 | 0.824 | 0.821 |
| 1 % | 27 | 14 | 0.792 | 0.771 | 0.784 |
| 3 % | 81 | 17 | 0.834 | 0.833 | 0.826 |
Full graph: GCN 0.870 / GAT 0.854 / GIN 0.854. Not monotone in size, one distillation seed; do not read it as a ranking.
