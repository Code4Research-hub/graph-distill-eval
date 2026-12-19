"""GDEM's OWN ratio definition and the (dataset, ratio) pairs that have tuned
hyperparameters in the original config_distill.json."""

RATIO_DEFINITION = (
    "reduction_rate r: n_syn = int(r * |labeled train nodes|) synthetic nodes "
    "(fraction of the TRAIN set, not of the whole graph; r=1.0 -> as many nodes as train labels). "
    "Class counts follow the train label distribution (max(int(r*n_c),1) per class). "
    "NOT to be confused with GDEM's hyperparameter `ratio` (=K1/K, share of smallest eigenvalues)."
)

RATIOS = {
    "citeseer":   [0.25, 0.5, 1.0],
    "pubmed":     [0.25, 0.5, 1.0],
    "ogbn-arxiv": [0.001, 0.005, 0.01],
    "flickr":     [0.001, 0.005, 0.01],
    "reddit":     [0.0005, 0.001, 0.005],
    # squirrel / twitch-gamer exist in the original repo but are outside our dataset list
}

# datasets whose features the original code standardizes (StandardScaler fit on train rows,
# DataGraphSAINT path); every other dataset goes through T.NormalizeFeatures (row-normalize)
STANDARDIZE_FEATURES = {"flickr", "reddit", "ogbn-arxiv", "ogbn-products"}

# Spectrum policy. Original uses full eigh on small graphs and truncated eigsh (1000 smallest
# + 1000 largest eigenpairs, tol 1e-5) only for these names. We extend the truncated spectrum to
# every graph whose LCC is larger than FULL_EIGH_MAX_N (dense eigh infeasible), same files/format.
ORIGINAL_TRUNCATED = {"ogbn-arxiv", "flickr", "reddit", "twitch-gamer"}
FULL_EIGH_MAX_N = 20000
TRUNC_K = 1000

# Borrowed hyperparameters for (dataset, ratio) pairs with no tuned config. Marked untuned in metadata.
# Donor = tuned dataset of similar size/type; the donor's nearest ratio (log scale) is used and
# eigen_k is set to n_syn (every tuned config has eigen_k == n_syn).
DONOR = {"cora": "citeseer", "photo": "pubmed", "computers": "pubmed", "cs": "pubmed",
         "physics": "pubmed", "ogbn-products": "ogbn-arxiv"}
