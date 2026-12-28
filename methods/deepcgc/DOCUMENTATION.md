# DeepCGC — Deep Clustering-based Graph Condensation (Gao et al., IEEE TKDE 38(3), 2026)
Original code: `original/` (XYGaoG/DeepCGC as uploaded 2026-12-26, unmodified, byte-checked; no commit id). Variant run: graph generation
(`generate_adj=1`). DeepCGC-X (identity adjacency) is structure-free and out of scope. Needs `faiss` (`pip install faiss-cpu`) and `pyyaml`.
Not bi-level and no GNN (`uses_gnn=False`), but it IS gradient-trained: a small invertible NICE flow on the N x d propagated features, 60 epochs max
(about 7-15 s on Cora, 40 s on PubMed on 4 CPU cores). It runs the flow on ALL N nodes (loss on the labelled ones), so memory grows with N x d.

## Pipeline (all steps are the authors' functions; main.py is re-stated line by line)
H = Â² X (`conv_graph`, symmetric-normalised, 2 hops) → per-class k-means (faiss) on f(H) at epoch 0 → train f with cross-entropy to the cluster
pseudo-labels (cosine logits / temperature) + σ·centroid-independence + δ·KL(consistency under feature masking) → after `warmup`, every `update_iter`
epochs the pseudo-labels are re-assigned by a per-class Sinkhorn optimal-transport plan (`gen_label` 'OT') → centroids C = M Z (class-wise cluster
means) → H' = f⁻¹(C) → A' = 1[cos(H'ᵢ,H'ⱼ) > adj_T] (`get_adj`) → closed-form X' (`get_feature`). Output: x (n_syn × d), binary undirected
edge_index, hard labels, no `y_soft`.

## What the adapter decides
* **Labels:** only `distill_mask` labels; all others set to 0 before DeepCGC sees them (test: scrambling held-out labels gives bit-identical output).
  The authors use only the public train labels (Cora 140), so DeepCGC sees far more labels here (Cora heldout: 2,166).
* **Graph:** all nodes' features and edges (transductive); the authors' inductive Flickr/Reddit setting (train sub-graph) is not used.
* **Pseudo-label expansion not run.** `mask_gen` on cora/citeseer adds up to 5·|train| pseudo-labelled nodes (label-scarce setting, 5 %/4 % labels). In
  our regimes every non-held-out node is labelled, so it would add nothing, and its `torch.topk(k=5·|train|)` exceeds N and crashes. The adapter
  calls the original `mask_gen` through its plain branch (dataset_name `generic`) for every dataset. Recorded as `pseudo_label_expansion`.
* **Budget:** n_syn = int(r·N) → rate n_syn/#distill nodes → original `generate_labels_syn` (class share, minimum 1, largest class takes the remainder).
* **Feature space:** same as CGC (raw: Cora, Citeseer, Flickr, Products and the five datasets without an author loader; standardised on arxiv/Reddit).
  `feat_norm` stored, `gcf_hops = 0`.
* **Hyper-parameters** (adj_T, alpha, epsilon, ot_epochs, update_iter, warmup, temperature, delta, noise_level, sigma, lr_ot, weight_decay_ot): the
  authors' `config/<ds>.yaml` block of the closest native size (log scale) of the same dataset, `tuned` only within 10 %, else `borrowed`; the
  argparse defaults of main.py for datasets without a yaml (pubmed, photo, computers, cs, physics, ogbn-products), flagged. The yaml rows were
  tuned on the GCN validation accuracy at the authors' split and size, not on our 0.5/1/3 % grid. At our grid NO Cora row is within 10 %.
* **Self-loops:** `get_adj` keeps the diagonal (cos(h,h)=1 > T), so the authors' graph has a self-loop on every node. They are dropped in
  `to_pyg` (recorded: `self_loops_dropped`). GCNConv adds a weight-1 self-loop to a node lacking one, so the authors' own GCN evaluation is unchanged;
  GIN would count them twice and the edge-count accounting would be inflated by N. CGC's `get_adj` already zeroes the diagonal.
* **The two `exit(0)` calls:** `gen_label` exits when the OT step yields NaN or a class with an empty cluster (hard argmax of the Sinkhorn plan);
  the adapter catches the SystemExit and reports status `NO_CONFIG` with the class budget and epoch (a test forces it with ε = 1e-9). Nothing is
  retried or repaired. main.py's `exit(0)` on "no edges" can never trigger (the diagonal is never empty), so edgeless graphs are produced and
  flagged (`no_edges`, `graph.undirected_edges`, `graph.isolated_nodes`).

## Verified against the code and the paper (reported, NOT fixed)
1. **Ratio/config.** `load_hyperparams` raises for any ratio without a yaml block; `ratio_transfer` returns None (crash) for unlisted ratios on
   cora/citeseer/arxiv. The yaml exists for cora, citeseer, arxiv, flickr, reddit ONLY — none for ogbn-products, although the paper evaluates it and
   `get_dataset` has no products branch either (the upload is incomplete for products).
2. **Hops.** Paper: K = 2 for original and condensed graphs. Code: `conv_graph` 2 steps, but `get_feature` multiplies Â' three times (Â'³; a test checks it),
   as in CGC. Not changed.
3. **Centroids are cluster means.** The paper says centroids Z' are trainable parameters updated with f. In the code the classifier weights are
   overwritten by `update_classifier` (C = M Z) after every epoch ≥ 1, and the independence loss uses C = M Z, so the final centroids are class-wise means of
   the current embeddings; at epoch 0 the classifier is the random nn.Linear init. KL uses `reduction='mean'` (extra 1/K vs the paper's 1/N Σ KL).
4. **Mask ratio.** Paper: mask ratio fixed to 0.5; yaml has noise_level 0.5 for every row, the argparse default is 0.1 (used for datasets without a yaml).
5. **Warm-up vs epochs.** Rows with `warmup` ≥ `ot_epochs` never run OT (Cora 0.052: warmup 30 > ot_epochs 20): pure k-means pseudo-labels. Count
   in `ot_refreshes`.
6. **Edges.** The structured output is edgeless or nearly so: Cora, borrowed rows: 0 edges at 0.5/1/3 %; even at the authors' own Cora size (70 nodes,
   tuned row, adj_T 0.99) 0 edges; Citeseer 0.5 %: 0; PubMed 1 % (argparse defaults, adj_T 0.95): 37 edges, 156 of 197 nodes isolated. The authors' yaml
   shows the same accuracy for graph and graphless Cora rows (83.2 ± 0.6 vs 83.2 ± 0.5), consistent with edgeless graphs. Lowering adj_T on Cora 1 %
   (diagnostic, `hparams={"adj_T": …}`): 0.8 → 22 edges, 0.5 → 240, 0.3 → 342. Do not read the structured variant as using graph structure.
7. **Dependencies.** faiss (new for Kaggle), pyyaml; the same module-level imports as CGC (gdown/ogb/PyG dataset classes are stubbed if missing).
   The authors' pins (torch 1.9, PyG 2.0.3) are not needed: runs on torch 2.8 / PyG 2.8 / SciPy 1.18.
8. Smaller: faiss k-means has a fixed internal seed; `normalize_adj_sparse` adds self loops only if entry [0,0] is empty (CGC finding, unchanged).

## Check on Cora (seed 0, heldout 0.2, 3 init seeds, 200 epochs; borrowed settings; GCN / GAT / GIN)
| r | nodes | edges | GCN | GAT | GIN |
|---|---|---|---|---|---|
| 0.5 % | 13 | 0 | 0.784 | 0.757 | 0.780 |
| 1 % | 27 | 0 | 0.868 | 0.838 | 0.839 |
| 3 % | 81 | 0 | 0.874 | 0.838 | 0.849 |
Full graph GCN 0.870 / GAT 0.854 / GIN 0.854; CGC (same table, its own doc): GCN 0.851 / 0.792 / 0.834. One distillation seed, borrowed
settings, edgeless graphs: the models effectively learn an MLP on class-centroid features and the REAL graph supplies the propagation at test time.
Not a ranking of the two methods.

## Empty clusters on the full graph (NO_CONFIG on Flickr, ogbn-arxiv 3 %, Reddit 0.5/1 %) — finding of 2026-12-27
`gen_label`'s OT step takes a hard argmax of a 3-iteration Sinkhorn plan; if a class ends with an empty cluster the ORIGINAL calls `exit(0)`
(silent end, no graph). The adapter reports it as `NO_CONFIG` with the class budget and epoch. Kaggle logs: Flickr 0.5 % (class 6: 188 of 191
clusters), arxiv 3 % (828 of 837), Reddit 0.5 % (47 of 75; cluster sizes 1 … 1,830) and 1 % (128 of 131); arxiv 0.5 % and 1 % ran.
**Control (EVIDENCE IS FLICKR ONLY, ONE SEED (0), CPU, 446 condensed nodes = the authors' size):**
| input | result |
|---|---|
| unmodified original main.py, authors' setting (train sub-graph 44,625 nodes, all their labels) | runs |
| our adapter, same input | runs (same 155 diagonal entries as the original) |
| train sub-graph, 80 % of its labels | runs |
| FULL graph, the authors' train labels only | empty cluster at the first OT step (epoch 30) |
| FULL graph, our 80 % labels | empty cluster (class 6: 188 of 191) |
So on Flickr the trigger is condensing from the FULL graph (not the number of labels, not the adapter); the authors condense the train sub-graph. Their
propagated features on the full graph are smoother (class 6: mean pairwise cosine 0.94 vs 0.82, mean degree 10 vs 5), which is consistent with, but
does not prove, why the plan is less balanced; a smaller OT epsilon (0.02) did not fix it. A bigger budget makes it likelier (arxiv). The paper
says nothing about empty clusters or failed runs. Nothing is changed in the method or the protocol. Not tested: arxiv/Reddit controls at the
authors' setting, other seeds. The Flickr run at the authors' setting is kept as a separately labelled reference in
`reference/deepcgc_flickr_authors_setting/` (outside the main results; the condensed graph is edgeless).
