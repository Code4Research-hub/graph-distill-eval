"""GCond's own reduction rate, the authors' per-dataset settings (scripts/run_main.sh, README) and the project's ratio definition."""
import math

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). GCond's own `--reduction_rate` (`--r`) is a fraction of the "
    "LABELLED TRAINING nodes: n_syn = int(#train * r) (Cora r=0.25/0.5/1 x 140 = 35/70/140 nodes = 1.3/2.6/5.2 % of all nodes; Citeseer x 120; ogbn-arxiv "
    "0.001/0.005/0.01 x 90,941; Flickr 0.001/0.005/0.01 x 44,625; Reddit 0.0005/0.001/0.002/0.005 x 153,431). The adapter passes (n_syn + 0.5)/#labelled so the "
    "authors' arithmetic (per class max(int(count*r),1), largest class takes the rest) gives exactly n_syn nodes.")
TRAIN_SIZE = {"cora": 140, "citeseer": 120, "ogbn-arxiv": 90941, "flickr": 44625, "reddit": 153431}
# flags of scripts/run_main.sh (everything not listed = the training script's argparse default); keys are argparse names of train_gcond_transduct.py
CORA_ROW = dict(nlayers=2, sgc=1, lr_feat=1e-4, lr_adj=1e-4, epochs=600)
SETTINGS = {
    "cora": {r: dict(CORA_ROW) for r in (0.25, 0.5, 1.0)},
    "citeseer": {r: dict(CORA_ROW) for r in (0.25, 0.5, 1.0)},
    "ogbn-arxiv": {r: dict(nlayers=2, sgc=1, lr_feat=0.01, lr_adj=0.01, inner=3, epochs=1000) for r in (0.001, 0.005, 0.01)},
    # main_run.sh runs these two with train_gcond_induct.py (--outer=10 --inner=1, and sgc=2 for Flickr = SGC-multi); the transductive agent, used here for every
    # dataset, has no such branch: Flickr keeps sgc=1 (SGC), outer/inner come from its get_loops() (20/10) -> recorded as departures
    "flickr": {r: dict(nlayers=2, sgc=1, lr_feat=0.005, lr_adj=0.005, epochs=1000) for r in (0.001, 0.005, 0.01)},
    "reddit": {r: dict(nlayers=2, sgc=1, lr_feat=0.1, lr_adj=0.1, epochs=1000) for r in (0.0005, 0.001, 0.002, 0.005)},
}
RATIOS = {ds: sorted(rows) for ds, rows in SETTINGS.items()}
TUNED_TOL = 0.10
# datasets without a row: README's example command (Cora flags) for the small Planetoid-style graphs, the arxiv row for the big one
FALLBACK = {"pubmed": ("cora", "README example command / Cora row"), "photo": ("cora", "Cora row"), "computers": ("cora", "Cora row"), "cs": ("cora", "Cora row"),
            "physics": ("cora", "Cora row"), "ogbn-products": ("ogbn-arxiv", "ogbn-arxiv row")}


def native_n_syn(ds, rr):
    return int(TRAIN_SIZE[ds] * rr)


def nearest_row(ds, n_syn):
    rr = min(SETTINGS[ds], key=lambda r: abs(math.log(max(n_syn, 1) / max(native_n_syn(ds, r), 1))))
    return rr, native_n_syn(ds, rr)


def feature_mode(ds):
    """Authors' loaders: Planetoid = NormalizeFeatures (row); ogbn-arxiv/Flickr/Reddit (GraphSAINT files) = StandardScaler fit on the train rows."""
    return {"ogbn-arxiv": "standard", "flickr": "standard", "reddit": "standard", "ogbn-products": "standard"}.get(ds, "row")
