"""Bonsai's own budget and the project's ratio definition."""

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). Bonsai's own `--target_size_frac` is a "
    "fraction of the BYTES of the full dataset: size_full = (N*F*c + E*2)*2 with c = 1 for integer and 2 for float features (F = ALL feature columns, "
    "E = directed edges), while a selected node costs only its non-zero feature ints (after a decision-tree column selection) plus 2 ints per edge. "
    "On sparse binary graphs such as Cora a native 1 % byte budget therefore buys on the order of N/2 nodes, not 0.01 N. With budget='nodes' (the "
    "default) the adapter searches target_size_frac so that the original algorithm returns about n_syn nodes; with budget='bytes' the ratio IS "
    "target_size_frac and the node count is whatever comes out."
)
RATIOS = {}                       # bonsai has no per-dataset native ratio grid in the code beyond run.sh's 0.005 / 0.01 / 0.03 byte fractions
SAINT = {"flickr", "ogbn-arxiv", "reddit"}                                   # the authors' StandardScaler datasets (GraphSAINT files)
AUTHOR_DATASETS = {"cora", "citeseer", "pubmed", "flickr", "ogbn-arxiv", "reddit"}   # run.sh; products is listed in argparse but has no loader
# dtype of the features in the authors' byte formula (main.py): int for cora/citeseer/flickr, float for arxiv/reddit/pubmed. Not defined by the
# authors for photo/computers/cs/physics (bag-of-words 0/1 -> int) and ogbn-products (float embeddings -> float): borrowed, flagged in the result.
DTYPE = {"cora": "int", "citeseer": "int", "flickr": "int", "ogbn-arxiv": "float", "reddit": "float", "pubmed": "float",
         "photo": "int", "computers": "int", "cs": "int", "physics": "int", "ogbn-products": "float"}
# feature-cost branch of main.py: 'binary' (cost = sum of the feature row; also taken by 'pubmed' because the code tests the spelling 'PubMed'),
# 'nnz' (flickr, multiplier 2), 'dense' (arxiv, reddit: cost = #columns, multiplier 2; products borrowed)
FEATURE_BRANCH = {"cora": "binary", "citeseer": "binary", "pubmed": "binary", "photo": "binary", "computers": "binary", "cs": "binary",
                  "physics": "binary", "flickr": "nnz", "ogbn-arxiv": "dense", "reddit": "dense", "ogbn-products": "dense"}
