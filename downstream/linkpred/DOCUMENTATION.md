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

## Dense training graphs: negative sampling and the time limit (2026-12-27)
**Why it was slow.** `sample_negatives` drew random pairs and rejected edges with `torch.isin` against ALL edge codes, up to 50 rounds per epoch, 300 epochs,
5 seeds. On a dense graph (GCGP) that costs seconds per epoch and, because only 50 rounds were allowed, it often stopped short of the number of negatives it
asked for. Measured on CPU, one epoch: n=1,164 / density 0.75: 2.3 s (got 322k of 339k available non-edges); n=3,000 / 0.51: 22 s; n=7,000 / 0.36: 43 s.
**Fix (`NegPool`, our evaluator code only).** Training graphs with more than 10 % of all ordered pairs as edges (and n² ≤ 4·10⁸) list their non-edges ONCE: if k ≥ #non-edges
every epoch uses all of them (nothing to sample), else k are drawn uniformly without replacement per epoch (seeded, on the training device). Sparse graphs run the
old sampler unchanged and are bit-identical (a test compares the draws). The protocol (uniform negatives over non-edges, k = #positive pairs) is the documented one;
the result records `negative_sampling.mode` (rejection | all | subset). **Effect on finished results:** sparse graphs (<= 10 % density) unchanged; dense graphs:
unchanged in distribution, and when the old sampler had reached all non-edges the training set is the same; where it had stopped short or sampled a subset the
exact negatives differ, so scores can shift slightly: rerun dense (GCGP) link-prediction results if exact comparability with older runs matters.
Remaining cost on a dense graph is the GCN itself (edges x hidden per layer); it can still run out of memory, which is reported as OOM.
**Time limit (distilled graphs only).** `evaluate.py --task linkpred --method ...` stops an evaluation that has run longer than its limit and stores status
`TIMEOUT` (not OOM; no scores; `seeds_completed`, `stopped_at_epoch`, `time_limit`, `time_limit_source`). `--time-limit auto` (default) = the measured `seconds` of the
FULL-graph link-prediction result of the same dataset (`<out>/linkpred/<ds>_full_<mode>.json`, else `results/`), scaled by the number of seeds, never below
`--time-limit-floor` (60 s: small graphs take seconds, noise); no usable reference (missing, or the full run failed/OOM) -> `--time-limit-fallback` (1800 s);
`--time-limit off` or a number of seconds. Both runs are timed from the start of the evaluation (graph/operators/training/test), data loading excluded; compare
only runs on the same GPU. The check happens once per epoch, so a run can overshoot by up to one epoch. The full-graph run itself has no limit.
The Kaggle cell `kaggle/run_all.py` runs the full-graph link-prediction first for each dataset.
