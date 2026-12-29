"""ClustGDD's own reduction rate, the authors' per-dataset settings (main_transduct.sh / main_induct.sh) and the project's ratio definition."""
import math

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). ClustGDD's own `--reduction_rate` is a fraction of the "
    "TRAINING nodes: n_syn = int(#train * reduction_rate) (Cora 0.25/0.5/1.0 x 140 = 35/70/140 = 1.3/2.6/5.2 % of all nodes; Citeseer x 120; ogbn-arxiv "
    "0.001/0.005/0.01 x 90,941; Flickr 0.001/0.005/0.01 x 44,625; Reddit 0.0005/0.001/0.005 x 153,431). The adapter passes (n_syn + 0.5) / #train so the "
    "original arithmetic yields exactly n_syn clusters; labels of the synthetic nodes come from the clustering itself."
)
# native training-set sizes of the authors' splits
TRAIN_SIZE = {"cora": 140, "citeseer": 120, "ogbn-arxiv": 90941, "flickr": 44625, "reddit": 153431}
# the released scripts' arguments per (dataset, reduction_rate); keys are the argparse names of train_clustgdd_*.py (everything not listed = the script's default)
BASE = {"alpha": 0.8, "predropout": 0.6, "frcoe": 0.01, "predcoe": 1.0}
SETTINGS = {
    "cora": {1.0: dict(prop_num=20, postprop_num=2, alpha=0.8, predropout=0.6, sp_ratio=0.4, preep=80, postep=2000, frcoe=0.01, predcoe=1.0),
             0.5: dict(prop_num=5, postprop_num=2, alpha=0.8, predropout=0.6, sp_ratio=0.4, preep=80, postep=2000, frcoe=0.01, predcoe=1.0),
             0.25: dict(prop_num=5, postprop_num=2, alpha=0.8, predropout=0.7, sp_ratio=0.06, preep=80, postep=2000, frcoe=0.01, predcoe=1.0)},
    "citeseer": {0.25: dict(prop_num=2, postprop_num=1, alpha=0.8, predropout=0.7, sp_ratio=0.06, preep=120, postep=80, frcoe=0.01, predcoe=1.0),
                 0.5: dict(prop_num=2, postprop_num=1, alpha=0.5, predropout=0.8, prewd=0.0002, sp_ratio=0.21, preep=100, postep=200, hidden=128,
                           frcoe=0.01, predcoe=0.05),
                 1.0: dict(prop_num=2, postprop_num=1, alpha=0.5, predropout=0.7, sp_ratio=0.2, preep=200, postep=200, frcoe=0.01, predcoe=0.9, w1=0.1)},
    "ogbn-arxiv": {0.001: dict(prop_num=20, postprop_num=10, alpha=0.92, predropout=0.6, sp_ratio=0.1, preep=1000, postep=1000, frcoe=1.4, predcoe=0.0125),
                   0.005: dict(prop_num=18, postprop_num=10, alpha=0.91, predropout=0.6, sp_ratio=0.1, preep=1000, postep=1000, frcoe=1.9, predcoe=0.025),
                   0.01: dict(prop_num=20, postprop_num=10, alpha=0.92, predropout=0.6, sp_ratio=0.1, preep=1000, postep=1000, frcoe=1.0, predcoe=0.025)},
    # main_induct.sh (run by the authors with the INDUCTIVE script; here used with the transductive agent for every dataset)
    "flickr": {0.01: dict(prop_num=2, postprop_num=2, alpha=0.8, predropout=0.6, sp_ratio=0.5, preep=2000, postep=2000, frcoe=0.2, predcoe=0.8, w1=0.8),
               0.005: dict(prop_num=2, postprop_num=1, alpha=0.8, predropout=0.6, sp_ratio=0.5, preep=2000, postep=2000, frcoe=0.2, predcoe=0.8, w1=1.0),
               0.001: dict(prop_num=2, postprop_num=2, alpha=0.8, predropout=0.6, sp_ratio=0.5, preep=2000, postep=2000, frcoe=0.2, predcoe=0.8, w1=0.8)},
    "reddit": {0.005: dict(prop_num=20, postprop_num=10, alpha=0.95, predropout=0.6, sp_ratio=0.1, preep=1000, postep=1000, frcoe=0.8, predcoe=0.05, w1=0.01),
               0.001: dict(prop_num=10, postprop_num=7, alpha=0.92, predropout=0.6, sp_ratio=0.1, preep=800, postep=600, hidden=512, frcoe=3.3,
                           predcoe=0.024, w1=0.015),
               0.0005: dict(prop_num=10, postprop_num=7, alpha=0.92, predropout=0.6, sp_ratio=0.1, preep=800, postep=600, hidden=512, frcoe=3.5,
                            predcoe=0.038, w1=0.015)},
}
RATIOS = {ds: sorted(rows) for ds, rows in SETTINGS.items()}
TUNED_TOL = 0.10                      # as for CGC/DeepCGC: a row counts as tuned only if its native size is within 10 % of n_syn


def native_n_syn(ds, rr):
    return int(TRAIN_SIZE[ds] * rr)


def nearest_row(ds, n_syn):
    """(rr, native_n_syn) of the authors' row of dataset `ds` closest to n_syn on a log scale."""
    rr = min(SETTINGS[ds], key=lambda r: abs(math.log(max(n_syn, 1) / max(native_n_syn(ds, r), 1))))
    return rr, native_n_syn(ds, rr)


def feature_mode(ds):
    """Feature space of the authors' loaders: Planetoid = PyG NormalizeFeatures; ogbn-arxiv = NormalizeFeatures then StandardScaler on the train rows;
    Flickr/Reddit (GraphSAINT loader) = StandardScaler on the train rows. Others borrowed: row for the small citation/co-purchase graphs, row_standard for products."""
    return {"ogbn-arxiv": "row_standard", "flickr": "standard", "reddit": "standard", "ogbn-products": "row_standard"}.get(ds, "row")
