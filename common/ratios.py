"""Ratio grid. Project control: ratio r = synthetic nodes / ALL nodes, n_syn = int(r*N), for every method (each adapter
translates it into the method's own input without changing the method). Byte size is reported next to every result
(common/size.py).

DECIDED (user, 12-23, edited): three ratios for every dataset, whatever the original papers used: 0.5%, 1%, 3%.
Out-of-memory is reported as OOM. Where int(r*N) < number of classes the run gets status TOO_FEW_NODES (see
methods/base.py); nothing is silently raised.
Use: python distill.py --dataset cora --method gdem --common-ratios
"""
NUM_NODES = {"cora": 2708, "citeseer": 3327, "pubmed": 19717, "photo": 7650, "computers": 13752, "cs": 18333,
             "physics": 34493, "flickr": 89250, "ogbn-arxiv": 169343, "reddit": 232965, "ogbn-products": 2449029}
NUM_CLASSES = {"cora": 7, "citeseer": 6, "pubmed": 3, "photo": 8, "computers": 10, "cs": 15, "physics": 5,
               "flickr": 7, "ogbn-arxiv": 40, "reddit": 41, "ogbn-products": 47}

RATIOS = [0.005, 0.01, 0.03]                          # 0.5%, 1%, 3%
COMMON_RATIOS = {ds: list(RATIOS) for ds in NUM_NODES}


def too_few_nodes():
    """(dataset, ratio, n_syn, classes) for every grid point with fewer synthetic nodes than classes"""
    return [(ds, r, int(r * NUM_NODES[ds]), NUM_CLASSES[ds]) for ds in NUM_NODES for r in RATIOS
            if int(r * NUM_NODES[ds]) < NUM_CLASSES[ds]]
