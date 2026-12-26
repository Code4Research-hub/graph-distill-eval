"""DiffClus hyperparameters per dataset.

The authors' tuned values live in original_diffclus/configs/hpo_best_params.py (7 datasets: cora, citeseer, pubmed, photo, computers, cs,
physics) and are read from there at run time (never copied). Two caveats are carried into every result:
  * the 7 sets were tuned on the FULL real graphs, so they are not tuned for a distilled graph (any ratio);
  * physics and pubmed share four identical values (momentum, drop_edge_p_2, drop_feat_p_2, coassign_floor_mult); the authors' own file
    says this was never confirmed as a genuine tie. Kept exactly as given.

EXTRAPOLATED settings for flickr, ogbn-arxiv, reddit, ogbn-products (rule fixed 2026-12-26 BEFORE any clustering score on these four was
seen; no tuning was or will be done for them; results are labelled `extrapolated`, never `tuned`):
  * Rationale (Shashwat): the full-graph baseline on these graphs is trained on partition mini-batches of about 20k nodes
    (downstream/clustering/minibatch.py), the size of the tuned large graphs (pubmed 19.7k, computers 13.8k, cs 18.3k, physics 34.5k).
  * Base group = {pubmed, computers, cs, physics}, the tuned graphs of that size; they nearly agree (hidden 128, knn_k 20, ppr_hops 5).
  * Every numeric key = the MEDIAN of the DISTINCT values of the group (the pubmed/physics tie counts once, so it is not double counted);
    integer keys (hidden_dim, ppr_hops, knn_k) are rounded.
  * Cluster-count dependent keys are NOT adjusted (40/41/47 clusters here vs at most 15 in the tuned graphs): coassign_floor_mult acts
    relative to 1/K (gate: co-assignment > mult/K), so it already scales; temp has no principled rescaling and is a guess.
  * Training length = the tuned runs' number of optimiser steps (1000 + 500); on the mini-batch runs one step is one batch, so a node is
    seen steps x batch/N times (arxiv ~118 passes, flickr ~224, reddit ~86, products ~8: the weakest case).
  * The SAME values are used for the full-graph baseline and for distilled graphs of these four datasets, so they stay comparable.
    Any clustering result on these datasets saved before 2026-12-26 used the old single-donor values (flickr: pubmed; the others: physics),
    config_source "borrowed:*", and is out of date.
"""
from __future__ import annotations

import numpy as np

EXTRAPOLATED = ("flickr", "ogbn-arxiv", "reddit", "ogbn-products")
BASE_GROUP = ("pubmed", "computers", "cs", "physics")
INT_KEYS = ("hidden_dim", "ppr_hops", "knn_k")

# training budget from original_diffclus/scripts/run.py defaults
EPOCHS_P1, EPOCHS_P2, N_LAYERS = 1000, 500, 2
AUTO_POOL_MAX_NODES = 20_000     # exact pool up to here; README: approximate pool for "Physics, or anything beyond"


def extrapolate(original: dict) -> dict:
    """median over the distinct values of the BASE_GROUP configs, per key (integer keys rounded)"""
    out = {}
    for k in original[BASE_GROUP[0]]:
        vals = sorted({round(float(original[d][k]), 12) for d in BASE_GROUP})
        m = float(np.median(vals))
        out[k] = int(round(m)) if k in INT_KEYS else m
    return out


def get_config(dataset: str, original: dict):
    """returns (hp dict, source): 'original' (tuned by the authors) or 'extrapolated:median(pubmed,computers,cs,physics)' (not tuned)"""
    if dataset in original:
        return dict(original[dataset]), "original"
    if dataset not in EXTRAPOLATED:
        raise KeyError(f"no DiffClus configuration rule for dataset {dataset!r}")
    return extrapolate(original), "extrapolated:median(" + ",".join(BASE_GROUP) + ")"
