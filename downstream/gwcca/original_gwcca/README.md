# GW-CCA evaluator for distilled graphs (standalone)

Label-free, GNN-free score of how well a small graph (A, X) preserves the feature-neighbour structure of a real graph.
Built on the closed-form graph-weighted CCA of Deng & Ming (LoG 2026, Eq. 4), used here with neighbours only (no self-connections).
CPU only; numpy, scipy, scikit-learn.

    pip install -r requirements.txt
    python run_sanity.py                         # Test 0, seconds, synthetic only
    python run_synth.py                          # Test A, ~5 min
    python run_small.py cora citeseer photo pubmed cs computers     # Test B, small graphs from real data
    python run_damage.py cora citeseer photo pubmed cs computers    # Test C, damage ladder on full graphs (CS/PubMed slow)
    python example.py                            # how to score your own graph
    python score_file.py cora candidate.npz 4 8  # score a saved graph

Datasets download into `data/` on first use (Computers/Photo/CS npz from shchur/gnn-benchmark, Cora/CiteSeer/PubMed from planetoid). Each run writes `results_*.json` here.
**Read `PASS_RULES.md` (and `PASS_RULES_S2.md` for S2) first: it fixes the score definition and the pass rules before any run. Do not edit it after running.**
Cora, CiteSeer and Photo were already seen with a prototype of this score (4 seeds); PubMed, CS and Computers are fresh. Reports separate them.

## Definition (matches the proofs)
Basis: top-k PCA of the real X (k = 32; 16 on synthetic). Each graph centres its projected features by its own mean; P = D^-1 A without self-loops, zero rows for isolated nodes;
both views are the centred features, C = Z'Z/n, T = Z'PZ/n.
Candidate: ridge 0.1*tr(C)/k, SVD of C^-1/2 T C^-1/2, top d directions -> W, H. Real graph: re-whiten each (symmetric, no ridge), score = tr(W'T_rH') / sum of the top-d singular values of the real graph.
At most 1 (checked in Test 0); 0 for a candidate without edges; negative = misleading. Use `Evaluator(A_real, X_real, k).score(A, X, d)`; the Evaluator is fitted once per real graph.

## Second score S2 (added)
Every test now reports two scores side by side, with the same commands: S1 (trace score above) and S2 (chance-corrected subspace score).
S2 = (||U'K||_F^2 / sum_{i<=d} sigma_i^2 - c)/(1 - c), K = C_r^-1/2 T_r C_r^-1/2, U = orthonormal basis of C_r^1/2 W (W = left projection from the candidate), c = (d/k)||K||_F^2 / sum_{i<=d} sigma_i^2. 0 if the candidate has no edges; negatives kept.
`Evaluator.scores(A, X, d)` returns (S1, S2); `Evaluator.gap(d)` is sigma_d - sigma_{d+1} of the real graph, printed by the tests (a small gap means the top-d subspace is unstable, e.g. Cora d=8).
Rules for S2 are in `PASS_RULES_S2.md` (separate file, written before running S2). Expect S2 to possibly miss the 90% gate at d=8 and 27 nodes. `example.py` / `score_file.py` still print S1; use `ev.scores` for both.

## Known behaviour (stated in advance)
- Unreliable at 13 nodes (reported, not gated).
- It compares directions only, so exaggerated homophily is NOT penalised (Test A prints how much higher such graphs score; it is information, not a gate).
- Candidate features must be in the same space as the real ones (same columns, same scaling; loaders row-normalise). A scaling of the whole candidate does not change the score.
- Self-loops were removed on purpose: with the paper's self-connected version, scrambled graphs sometimes won at 27 nodes in our quick check.
- Edge weights only matter relatively (rows are normalised). Coarsened graphs drop intra-cluster edges, which the score cannot see.
- Test C `delete` is gated only at the end points (see PASS_RULES.md).

Results of the code check during development (tiny runs, NOT the experiment): Test 0 passes for both scores; Test C on Cora passes for both; Test A with 6 draws per cell is too noisy to read.
