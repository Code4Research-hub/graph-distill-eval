"""DiffClus hyperparameters per dataset.

The authors' tuned values live in original_diffclus/configs/hpo_best_params.py (7 datasets: cora, citeseer, pubmed,
photo, computers, cs, physics) and are read from there at run time (never copied). Other datasets borrow a donor's values
and are flagged untuned. Two caveats are carried into every result:
  * the 7 sets were tuned on the FULL real graphs, so they are not tuned for a distilled graph (any ratio);
  * physics and pubmed share four identical values (momentum, drop_edge_p_2, drop_feat_p_2, coassign_floor_mult); the
    authors' own file says this was never confirmed as a genuine tie. Kept exactly as given.
Donor choice (a guess, by size / feature type; the user may change it): the largest tuned graph for the large ones.
"""
from __future__ import annotations

BORROW = {"flickr": "pubmed", "ogbn-arxiv": "physics", "reddit": "physics", "ogbn-products": "physics"}

# training budget from original_diffclus/scripts/run.py defaults
EPOCHS_P1, EPOCHS_P2, N_LAYERS = 1000, 500, 2
AUTO_POOL_MAX_NODES = 20_000     # exact pool up to here; README: approximate pool for "Physics, or anything beyond"


def get_config(dataset: str, original: dict):
    """returns (hp dict, source): 'original' or 'borrowed:<dataset>'"""
    if dataset in original:
        return dict(original[dataset]), "original"
    donor = BORROW[dataset]
    return dict(original[donor]), f"borrowed:{donor}"
