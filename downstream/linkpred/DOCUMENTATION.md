# Link prediction (task 3)

Code reused: `original_gcgp_linkpred/` (GCGP repo `link_pred/`, commit d81ed42, byte-identical, reference only). Protocol: 2-layer GCN (128 -> 64, ReLU, dropout 0.5),
dot-product decoder, BCE with as many freshly sampled negatives as positives, 300 epochs, Adam, validation AUC every 20 epochs, best-validation model, test AUC.
We also report average precision (AP).

## Shared edge split (decision: one per dataset)
`common/edges.py`: undirected pairs u<v of the real graph, 5 % validation, 10 % test (the authors' fractions), the rest train; equal numbers of validation and
test negatives sampled uniformly from non-edges of the FULL graph. Seeded (`edge_seed`, default 0), independent of method and run seed, hashed
(`edge_split_hash`). Same split for every method and for the full-graph baseline.

## Differences from the original scripts (all on purpose)
7. **Leak removed.** The original encodes with the test (or validation) positives as the message-passing graph. We encode the real graph with TRAIN edges only, for validation and test.
   (Features of the real graph that a method distilled in a propagated space are propagated over train edges only.)
8. **Full-graph baseline** trains on ALL train edges (the original uses only edges between public-split training nodes) and the real node features with the dataset's default normalisation.
9. **One protocol for every method** (the scripts differ: GCGP BCE lr 5e-4, GCond MSE on continuous weights lr 1e-3). OUR rule, flagged in every result (`positives_rule`):
   edge = off-diagonal entry with weight w > 0, target t = w / max positive weight (a binary graph has t = 1, i.e. exactly the original; a weighted graph gets a soft BCE target);
   non-edge = any other pair (w <= 0 or absent), negatives uniform over non-edges, as many as edges, re-drawn every epoch. GDEM's dense graph with negative weights therefore has
   non-edges (its non-positive entries). Message passing uses the graph as given: weights as they are if already normalized (GDEM), otherwise GCN normalisation with negative weights clamped to 0.
   lr = 1e-3 for everyone (the full-graph baseline's and GCond's value; GCGP's own 5e-4 is a one-method choice). Statuses: `NO_TRAIN_EDGES` (no w > 0 entry), `NO_NEGATIVES` (complete positive graph), `OOM`.
10. **Leakage through distillation.** A graph distilled from the FULL graph has seen the validation/test edges. `distill.py --lp-remove-edges` (and the same flag in `evaluate.py`) removes the shared
    validation/test edges before anything sees the graph; recorded as `lp_edges_removed` in the metadata. Without the flag, link-prediction results carry `leaky: true`. Shashwat decides which setting is the main one.
    Note this flag also gives NC/clustering a graph without those edges; use it consistently for all tasks of one run.

Everything else: `--task linkpred`, `--eval-seeds` (model-init / negative-sampling seeds), `--task-kwargs '{"epochs":100}'` for quick checks.
