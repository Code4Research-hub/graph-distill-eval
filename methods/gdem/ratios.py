"""GDEM's OWN ratio definition and the (dataset, ratio) pairs that have tuned
hyperparameters in the original config_distill.json."""

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes of the real graph, "
    "n_syn = int(r * N), whatever node_mode is. GDEM's ORIGINAL rate is a fraction of its labeled set "
    "(= data.distill_mask nodes here), so the adapter passes native = (n_syn+0.5)/|labeled|; it is "
    "recorded as native_ratio (and native_equiv_train_ratio vs the public train set). Not to be confused "
    "with GDEM's hyperparameter `ratio` (=K1/K, share of smallest eigenvalues)."
)

# Original tuned configs: (dataset, native rate over the PUBLIC train set). Used only to locate the
# tuned config closest in n_syn; sizes below are the public train-set and total node counts.
TUNED_NATIVE = {
    "citeseer":   [0.25, 0.5, 1.0],
    "pubmed":     [0.25, 0.5, 1.0],
    "ogbn-arxiv": [0.001, 0.005, 0.01],
    "flickr":     [0.001, 0.005, 0.01],
    "reddit":     [0.0005, 0.001, 0.005],
}
PUBLIC_TRAIN_SIZE = {"citeseer": 120, "pubmed": 60, "ogbn-arxiv": 90941, "flickr": 44625, "reddit": 153431}
NUM_NODES = {"citeseer": 3327, "pubmed": 19717, "ogbn-arxiv": 169343, "flickr": 89250, "reddit": 232965}

# GDEM's own paper settings expressed in the project ratio (fraction of ALL nodes). (n+0.5)/N so that
# int(r*N) reproduces the paper's n_syn exactly.
RATIOS = {ds: [round((int(r * PUBLIC_TRAIN_SIZE[ds]) + 0.5) / NUM_NODES[ds], 6) for r in rs]
          for ds, rs in TUNED_NATIVE.items()}

# datasets whose features the original code standardizes (StandardScaler fit on train rows,
# DataGraphSAINT path); every other dataset goes through T.NormalizeFeatures (row-normalize)
STANDARDIZE_FEATURES = {"flickr", "reddit", "ogbn-arxiv", "ogbn-products"}

# Spectrum policy. Original uses full eigh on small graphs and truncated eigsh (1000 smallest
# + 1000 largest eigenpairs, tol 1e-5) only for these names. We extend the truncated spectrum to
# every graph whose LCC is larger than FULL_EIGH_MAX_N (dense eigh infeasible), same files/format.
ORIGINAL_TRUNCATED = {"ogbn-arxiv", "flickr", "reddit", "twitch-gamer"}
FULL_EIGH_MAX_N = 20000
TRUNC_K = 1000

# Hyperparameters: the tuned config whose n_syn is closest (log scale) is used; "tuned" only if within
# TUNED_TOL of that config's n_syn, else flagged borrowed/untuned. eigen_k is always set to n_syn
# (every tuned config has eigen_k == n_syn). Datasets without tuned configs use their DONOR's.
TUNED_TOL = 0.10
# size of the random subset (fraction of all nodes) GDEM's feat-init MLP needs for best-epoch selection
INIT_SELECTION_FRAC = 0.10
DONOR = {"cora": "citeseer", "photo": "pubmed", "computers": "pubmed", "cs": "pubmed",
         "physics": "pubmed", "ogbn-products": "ogbn-arxiv"}
