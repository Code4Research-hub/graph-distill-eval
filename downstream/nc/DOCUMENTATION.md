# Node classification (from Bonsai's train_bonsai.py / model.py)

Originals kept verbatim in `original_bonsai/` (reference only, not imported). Code: `models.py`, `task.py`; entry: `evaluate.py`.

## Protocol
Train GCN / GAT / GIN (2 layers, hidden 128, 1024 for flickr/arxiv/reddit; Adam lr 1e-3, no weight decay, cross-entropy,
full batch) on the distilled graph; every epoch run the model on the REAL graph, keep the weights of the best-validation
epoch, report test accuracy. Mean +- std over `--eval-seeds` model-init seeds (the distilled graph is fixed).
Guesses to confirm: `--epochs 200` (Bonsai takes it as a CLI arg, no default), 5 seeds.

## Node sets (differs from Bonsai, on purpose)
Bonsai draws its own random 80/20 split (seed 42), which can overlap nodes whose labels distillation used.
Here TEST = the saved held-out set (labels never seen by distillation). VAL = seeded 30% of the non-held-out nodes (Bonsai's
ratio), used only for best-epoch selection on the real graph (standard, but note it uses real labels).
`node_mode=split`: public val/test. `node_mode=all`: refused (no held-out nodes) unless `--allow-leaky`, results flagged `leaky`.
The distilled graph's held-out hash must equal the real graph's, else the run aborts.

## Features
The real graph is passed through the same transform the method trained in (`distilled.feat_norm`, see `common/features.py`);
if missing, the dataset default is used and the result carries `feat_norm_warning`.

## Weighted / dense distilled graphs (GDEM)
GCN uses `edge_weight`; if `edge_weight_is_normalized` the GCN's own normalization and self loops are disabled (as GDEM's
original evaluation). GAT and GIN have no scalar edge weight, so for GDEM they see a COMPLETE graph with weights ignored; treat
those two numbers for GDEM with care (or restrict to GCN) - decision pending.

## Full-graph baseline
`python evaluate.py --task nc --dataset cora --full`: same models/epochs/selection, trained on the real graph with labels of
the non-held-out, non-validation nodes only, tested on the same held-out nodes. (Full-batch on Reddit/products will OOM and is reported as OOM.)
