"""CGC's own condensation sizes and the project's ratio definition."""

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). CGC's own `--ratio` is a fraction of "
    "the nodes of the authors' TRAINING set (Cora/Citeseer: 0.013/0.026/0.052 = 0.25/0.5/1 x the 140/120 public train labels; arxiv: "
    "0.001/0.005/0.01 x 90,941; inductive Flickr/Reddit: a fraction of the train sub-graph), translated into a rate by the original "
    "ratio_transfer, which returns None (crash) for an unlisted ratio on cora/citeseer/arxiv and passes the number through elsewhere. "
    "The adapter passes the rate n_syn/(#distillation nodes) to the original generate_labels_syn, so the original per-class allocation "
    "(class share, minimum 1, largest class takes the remainder) runs unchanged."
)

# authors' dataset names, training-set sizes (public splits) and node counts, from the paper (Table 8) and the code
AUTHOR_NAME = {"ogbn-arxiv": "arxiv", "ogbn-products": "products"}
TRAIN_SIZE = {"cora": 140, "citeseer": 120, "arxiv": 90941, "flickr": 44625, "reddit": 153932}
N_ALL = {"cora": 2708, "citeseer": 3327, "arxiv": 169343, "flickr": 89250, "reddit": 232965}
# native `--ratio` values with a tuned hyperpara() row, and the rate ratio_transfer / generate_labels_syn turns each into
NATIVE = {"cora": {0.013: 0.25, 0.026: 0.5, 0.052: 1.0},
          "citeseer": {0.009: 0.25, 0.018: 0.5, 0.036: 1.0},
          "arxiv": {0.0005: 0.001, 0.0025: 0.005, 0.005: 0.01},
          "flickr": {0.001: 0.001, 0.005: 0.005, 0.01: 0.01},
          "reddit": {0.0005: 0.0005, 0.001: 0.001, 0.002: 0.002}}
RATIOS = {ds: [round((int(TRAIN_SIZE[ds] * rate) + 0.5) / N_ALL[ds], 6) for rate in d.values()] for ds, d in NATIVE.items()}
NATIVE_N_SYN = {ds: {nat: int(TRAIN_SIZE[ds] * rate) for nat, rate in d.items()} for ds, d in NATIVE.items()}

TUNED_TOL = 0.10        # a hyperpara() row counts as "tuned" for us only if its node count is within 10 % of n_syn

# Feature space the authors condense in (scr/dataloader.py): Cora/Citeseer/Products raw features (no transform), Flickr raw (its
# StandardScaler is commented out), arxiv/Reddit StandardScaler fit on the TRAIN rows. Datasets without an author loader (pubmed, photo,
# computers, cs, physics) use raw features: a borrowed choice, flagged. The cosine threshold adj_T lives in this space.
STANDARDISED = {"ogbn-arxiv", "reddit"}
AUTHOR_LOADER = {"cora", "citeseer", "ogbn-arxiv", "reddit", "flickr", "ogbn-products"}


def feature_mode(dataset: str) -> str:
    return "standard" if dataset in STANDARDISED else "none"
