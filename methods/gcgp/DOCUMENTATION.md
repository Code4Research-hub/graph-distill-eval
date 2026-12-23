# GCGP: Efficient Graph Condensation via Gaussian Process

Paper: `Efficient_Graph_Condensation_via_Gaussian_Process.pdf` (project files). Code: github.com/WANGLin0126/GCGP, commit d81ed42,
copied unmodified to `original/` (`gcgp/`, `gcgp_ogb/`, `gcgp_reddit/`; see `original/_PROVENANCE.md`).

## Method in one paragraph
Learn synthetic features X_s, targets Y_s and a binary adjacency A_s so that Gaussian-process (kernel ridge) regression on the synthetic
set predicts the real training nodes' labels: pred = softmax(K(X_t, X_s~)(K(X_s~, X_s~)+ridge)^-1 Y_s), loss = MSE to one-hot, X_s~ = GCF(A_s, X_s, K).
Kernel SGNK (structure-free kernel; the graph enters through the fixed filter GCF = (D^-1/2 A_s D^-1/2)^K on the synthetic side and through
K pre-propagation hops of the real features on the target side). A_s is sampled from a relaxed Bernoulli with learned logits `Alpha`
(Gumbel-sigmoid, temperature annealed). No GNN is trained: `uses_gnn=False`.

## Which original code is run (and why) - checks of the points raised by the coordinator
1. **`gcgp_ogb/gpr.py` for every dataset.** In `gcgp/gpr.py` the line `G_s = self.GCF(A_s, G_s, self.K)` is commented out and `SGNK.nodes_gram`
   ignores both adjacency arguments, so there `Alpha` receives no gradient and the saved structure is a thresholded random matrix. In
   `gcgp_ogb/gpr.py` the line is active (this is what the paper describes). Tested: `Alpha.grad` is non-zero (`alpha_grad_first_step`), and a test
   asserts the line is active.
2. **Adjacency source and direction.** `gcgp_ogb/main.py` saves `sigmoid(A_s)>0.5` with `A_s = I`, i.e. only the identity, never learned edges. We take
   `GPR.discretize(Alpha, train=False)` (the method's own discretiser) at the LAST epoch. `Alpha` is not constrained to be symmetric, so the matrix is
   directed. DEFAULT: kept directed; size accounting then counts directed
   entries (`edge_symmetric=False`). **Orientation (bug found by the 12-23 diagnostic):** the method propagates GCF(A,X)=D^-1/2 A D^-1/2 X, so node i aggregates from j where A[i,j]=1, i.e. the PyG edge is [j; i]. The authors' downstream scripts (`link_pred_GCGP.py`, `generalization.py`) use `A.nonzero().t()` = [i; j], the TRANSPOSE of what the method trained with. We default to the method's orientation (`orientation="method"`); `orientation="authors_script"` gives theirs. On Cora 1% the GCN test accuracy was 0.17-0.35 with [i; j] and 0.69-0.74 with [j; i]. `method_kwargs {"symmetrize": true}` gives the OR graph (denser; edges the method did not select). Both densities are stored
   (`directed_density`, `density_after_or`; Cora 1%: 50% of ordered pairs, 70% of pairs after OR). The eval path computes `Alpha/(1+Alpha)` without clamping at 0 (the
   training path clamps), so `Alpha < -1` would become an edge; kept, counted as `alpha_entries_below_minus1`.
3. **The authors' saved learn_A=1 graphs are nearly empty** (checked on `link_pred/saved_GCGP`: 0 to 0.8 % off-diagonal density, CiteSeer 30 nodes and
   PubMed 15 nodes have no edge). They come from the small-dataset pipeline of point 1. Our runs behave differently: with `Alpha ~ 2U[0,1]`
   half of the entries start above the 0.5 threshold, and with the authors' lr/epochs only 4 to 13 % of the entries change side (`alpha_flip_frac`;
   Cora, 0.5/1/3 %), so the final graph is dense (64 to 76 % of pairs after OR) and mostly the random initialisation. This is reported, not changed. Edge count, density,
   isolated-node share are stored; a graph without edges gets link-prediction status `NO_TRAIN_EDGES` (not OOM).
4. **Last epoch, label scope.** The scripts report the best epoch by TEST accuracy but save the last epoch; we run the training loop (no test evaluation) and
   take the last epoch. Targets are only `data.distill_mask` nodes. n_syn = int(r*N) is GCGP's `cond_size`.
5. **Features.** The original standardises over all nodes and propagates K hops on the real (target) side (`gcgp_ogb/OgbLoader.py`); `gpr.forward` matches
   GCF(A_s, X_s, K) against that. So the saved X_s is the UN-propagated synthetic input and the matching evaluation transform is standardisation only:
   `feat_norm = {standard (mean, scale over all nodes), gcf_hops: 0}` (default). `method_kwargs {"eval_gcf_hops": K}` additionally propagates the real features K times
   (what the authors' `generalization.py` does for the `gcgp/` variant, whose synthetic filter is commented out); kept as an option, recorded in `feat_norm`.
6. **Config.** `original/*/config.txt` are read at run time. Tuned rows with learn_A=1 exist only for ogbn-arxiv (90/454/909) and Reddit (77/153/307);
   the small datasets were tuned with learn_A=0 (`gcgp/config.txt`). A run is `hparams_tuned=True` only if a learn_A=1 row of the same dataset is within 10 % of n_syn
   (at the 0.5/1/3 % grid: arXiv 0.5 % = 846 vs 909). Otherwise the closest row of the same dataset (learn_A=0, small datasets) or of a donor
   (CS, Physics -> PubMed; Flickr -> Reddit; ogbn-products -> ogbn-arxiv) is used and flagged. Per-family settings from the original scripts: small datasets lr 0.01, L 2, 200 epochs;
   OGB lr 0.005, L 1, 120 epochs (arXiv rows give theirs); Reddit/Flickr lr 0.005, L 1, 270 epochs, batch 8000, accumulate 8, no neighbour hops.

## Re-stated glue (`adapter.py`)
`main.py` is a script, so its training loop is restated step by step (init, optimisers with lr_A = lr_X, gradient accumulation, discretisation). The original
`OgbNodeDataLoader` is used (normalize_data, GCF, sub_A, train_loader); only its dataset reading is replaced by our Data. `A_t` is not built (SGNK ignores it).
Tested: our `gcf` equals the original filter; standardisation equals `normalize_data`.

## Labels
`y_s` are regression targets. Stored raw (`y_raw`); hard `y = argmax`; `y_soft = clamp(y_s, 0)` row-normalised (one-hot of the argmax if a row is all <= 0). The soft rule is our choice.

## Memory / limits
Dense n_syn x n_syn matrices and a dense kernel: large n_syn (ogbn-products 3 % = 73k nodes) will OOM; reported as OOM. Real-graph side is sparse.
