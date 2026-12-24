# Second score S2 (chance-corrected subspace score): pass rules, written 2026-12-24 BEFORE any run of S2
PASS_RULES.md and the gates of the first score (S1, trace score) are unchanged. Every test now computes and reports both; verdicts are separate.

## Definition
K = C_r^-1/2 T_r C_r^-1/2 on the real graph, singular values sigma_i. W = the left projection learned on the candidate (ridge 0.1, as for S1; NOT re-whitened).
U = orthonormal basis (QR) of C_r^1/2 W (same real C as in K). raw = ||U'K||_F^2 / sum_{i<=d} sigma_i^2.
c = (d/k) ||K||_F^2 / sum_{i<=d} sigma_i^2 (chance level of a random d-dim subspace). S2 = (raw - c)/(1 - c). A candidate with T = 0 scores 0. Negative values are kept.
The real-graph gap sigma_d - sigma_{d+1} is printed for every dataset/recipe and d.

## Gates: identical in form to S1
Test 0 (run_sanity.py): S2 unchanged (1e-9) under permutation, duplication, edge-weight scaling, joint and candidate-only feature scaling; S2 <= 1 + 1e-9 over 300 random candidates;
no-edge candidate = 0; real graph vs itself with ridge 1e-8: S2 >= 1 - 1e-6.
Test A (run_synth.py), Test B (run_small.py), Test C (run_damage.py): exactly the cells, d values, sizes, seeds and thresholds in PASS_RULES.md, applied to S2.
Expected in advance (from a quick check on Cora, CiteSeer, Photo and the original synthetic recipe, which therefore count as seen for S2): unreliable at 13 nodes;
at d = 8 and 27 nodes a 90% paired-win gate may be missed. Such misses are reported as failures, not retuned.
Exaggerated homophily is information only, as for S1.
Verdict for S2 = Tests 0, A, B, C all pass; S1 and S2 verdicts are reported side by side.
