# GW-CCA evaluator: pass rules (written 2026-12-24 BEFORE any experiment run; do not edit after running)

## Score (must match the proofs)
Real graph (A_r, X_r), candidate (A, X). Everything is deterministic given these.
1. Basis: top-k PCA directions V of X_r (k = 32 real data, 16 synthetic), real mean mu_r. Z = (X - mu_r) V for either graph.
2. Each graph centres Z by its OWN column mean. P = D^-1 A with the diagonal of A removed; isolated nodes get a zero row.
   Both views are Z. C = Z'Z/n, T = Z' P Z/n.
3. Candidate: C_l = C + 0.1 * tr(C)/k * I. SVD of C_l^-1/2 T C_l^-1/2 = U S V'. W = C_l^-1/2 U[:, :d], H = C_l^-1/2 V[:, :d].
   If T = 0 (no edges) the score is 0.
4. Real: W' = W (W' C_r W)^-1/2, H' = H (H' C_r H)^-1/2 (symmetric / Loewdin, floor 1e-10 relative, no ridge).
   Score = tr(W'^T T_r H') / (sum of the top-d singular values of C_r^-1/2 T_r C_r^-1/2).
Fixed, never tuned: ridge 0.1, k, d (real data: d = 4 and 8; synthetic: d = classes - 1), no self-loops.

## Test 0: maths checks (run_sanity.py), tolerance 1e-9 unless stated
PASS iff all of: score unchanged under node permutation, disjoint duplication of the candidate, scaling of all candidate edge weights,
joint scaling of X_r and X, and scaling of the candidate features alone; score <= 1 + 1e-9 for 300 random candidates;
no-edge candidate scores exactly 0; real graph scored against itself with ridge 1e-8 scores >= 1 - 1e-6.

## Test A: synthetic recipes (run_synth.py)
Recipes (classes, homophily h0, mean degree, feature noise): orig (3, .80, 10, 1.0), R1 (4, .70, 8, 1.5), R2 (5, .60, 12, 1.0), R3 (2, .85, 6, .7).
n_real = 2000, d_feat = 32, class-mean separation 1.0, 60 draws per cell, seed 20261225, sizes 27 / 81 / 243 gate; 13 is information only.
Candidates: same recipe; homophily 1/classes, max(h0-.35, 1/classes), h0-.2, h0-.1; no edges; scrambled edges; shuffled features;
exaggerated homophily min(1, h0+.1) (if > h0) and 1.0 (INFORMATION ONLY, see below).
PASS for a (recipe, size) cell iff (i) Spearman over [1/classes, h0-.35, h0-.2, h0-.1, h0] vs mean score >= .9 and
(ii) AUC(same > other draw) >= .9 for each of 1/classes, h0-.2, no edges, scrambled, shuffled.
Overall Test A passes iff all 12 cells (4 recipes x 27/81/243) pass. Failures are reported, not retuned.
Exaggeration is NOT gated: the score compares directions only (known limit). We report mean(same) - mean(exaggerated) and AUC.

## Test B: small graphs from real data (run_small.py)
Candidates = coarsening of the real graph into m supernodes (KMeans on 2-hop smoothed 32-dim PCA features, cluster-mean features, edge weight = edges between
clusters, intra-cluster edges dropped), and from the SAME clustering: shuffled features, scrambled edge weights, no edges. Random induced m-node subgraph is reported, not gated.
m = 13, 27, 81; d = 4 and 8; 10 seeds. Datasets: Cora, CiteSeer, Photo were already seen with a prototype of this score (4 seeds), so they are
"seen"; PubMed, CS, Computers are fresh. Report seen and fresh separately.
PASS for (dataset, m, d), m in {27, 81}, iff faithful > each damaged variant in >= 90% of seeds (paired) AND mean faithful score > 0.
m = 13 is reported only. A dataset passes Test B iff all its (m, d) cells at 27 and 81 pass.

## Test C: full-graph damage ladder (run_damage.py)
Damaged copy of the full real graph is the candidate; levels 0, .25, .5, .75, 1; 10 repeats; kinds: rewire (random endpoints, edge count kept), shuffle (fraction of
nodes get shuffled features), noise (Gaussian, sigma = level * 4 * std of X entries, added in PCA space, which is equivalent), delete (random edge deletion).
PASS for rewire / shuffle / noise iff Spearman(level, mean score) <= -.9 AND mean(0) - mean(1) >= 3 x max SD over repeats at any level.
delete: row-normalised P keeps the expected walk operator when random edges are removed, so only the end point is gated: score(1.0) = 0 and score(0) > 0. Other levels are reported.
Datasets Cora, CiteSeer, Photo (seen), PubMed, CS, Computers (fresh).

## Verdict
"Confirmed" only if Tests 0, A, B and C all pass on every dataset listed. Anything else is reported as not confirmed with the failing cells.
Known and expected, stated in advance: 13-node graphs are unreliable; exaggerated homophily is not penalised; candidate features must be in the real feature space.
