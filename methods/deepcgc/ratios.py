"""DeepCGC's own condensation sizes (identical to CGC's: same ratio_transfer / generate_labels_syn) and the project's ratio definition."""
from ..cgc.ratios import (AUTHOR_NAME, AUTHOR_LOADER, N_ALL, NATIVE, NATIVE_N_SYN, RATIOS, TRAIN_SIZE, TUNED_TOL,  # noqa: F401
                          feature_mode)

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). DeepCGC's own `--ratio` is a fraction of the "
    "nodes of the authors' TRAINING set translated by the same ratio_transfer as CGC (Cora/Citeseer: 0.013/0.026/0.052 = 0.25/0.5/1 x the 140/120 "
    "public train labels; arxiv: 0.001/0.005/0.01 x 90,941; inductive Flickr/Reddit: a fraction of the train sub-graph); it returns None (crash) for an "
    "unlisted ratio on cora/citeseer/arxiv and load_hyperparams raises for any ratio without a yaml block. The adapter passes the rate "
    "n_syn/(#distillation nodes) to the original generate_labels_syn, so the original per-class allocation (class share, minimum 1, largest class "
    "takes the remainder) runs unchanged."
)
# the yaml blocks ('ratio:<native>') exist for exactly these datasets (cora, citeseer, arxiv, flickr, reddit); NOT for ogbn-products
