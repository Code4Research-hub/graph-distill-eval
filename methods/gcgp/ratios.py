"""GCGP's own condensation sizes and the project's ratio definition."""

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N); passed to GCGP as its "
    "`cond_size` (gcgp_ogb/main.py --cond_size). GCGP's own paper sizes are a fraction of the labeled train set "
    "(small datasets: 0.25/0.5/1 x public train nodes) or an absolute node count (ogbn-arxiv 90/454/909, Reddit 77/153/307)."
)

# GCGP paper sizes in absolute nodes (0.25/0.5/1 x public train set for the small datasets, 20 labels per class)
PUBLIC_TRAIN_SIZE = {"cora": 140, "citeseer": 120, "pubmed": 60, "photo": 160, "computers": 200}
PAPER_SIZES = {ds: [round(f * n) for f in (0.25, 0.5, 1.0)] for ds, n in PUBLIC_TRAIN_SIZE.items()}
PAPER_SIZES["ogbn-arxiv"] = [90, 454, 909]
PAPER_SIZES["reddit"] = [77, 153, 307]
NUM_NODES = {"cora": 2708, "citeseer": 3327, "pubmed": 19717, "photo": 7650, "computers": 13752,
             "ogbn-arxiv": 169343, "reddit": 232965}
# project ratio that reproduces the paper size exactly under n_syn = int(r*N)
RATIOS = {ds: [round((s + 0.5) / NUM_NODES[ds], 6) for s in sizes] for ds, sizes in PAPER_SIZES.items()}

TUNED_TOL = 0.10                     # a config is "tuned" only if its size is within 10 % of n_syn
# datasets without any config row borrow the rows of a donor (flagged untuned)
DONOR = {"cs": "pubmed", "physics": "pubmed", "flickr": "reddit", "ogbn-products": "ogbn-arxiv"}
# per-family run settings taken from the original scripts
SMALL = {"cora", "citeseer", "pubmed", "photo", "computers", "cs", "physics"}     # gcgp/main.py defaults
FAMILY = {  # lr_X, L, epochs(default), train_batch, accumulate_steps, loader num_hops
    "small": dict(lr_X=1e-2, L=2, epochs=200, batch=5000, accumulate=10, num_hops=1),
    "ogb": dict(lr_X=5e-3, L=1, epochs=120, batch=5000, accumulate=10, num_hops=1),
    "reddit": dict(lr_X=5e-3, L=1, epochs=270, batch=8000, accumulate=8, num_hops=0),
}


def family(dataset: str) -> str:
    if dataset in SMALL:
        return "small"
    return "reddit" if dataset in ("reddit", "flickr") else "ogb"
