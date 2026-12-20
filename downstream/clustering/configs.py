"""Dink-Net hyperparameters per dataset (pretrain + finetune), from the README/scripts of the original repo.

Original (README of pretrain/, scripts/*.sh):            hid  pre_lr  pre_ep  ft_lr  ft_ep
  cora        512   1e-3  200   1e-2  200
  citeseer   1536   5e-4  200   1e-2  200
  amazon_photo (DGL) 512 1e-3  500   1e-2  100
  ogbn_arxiv  (DGL, 3 layers, batch 8192) 1500 1e-4 10 1e-4 30
We run the non-DGL DinkNet (1 GCN layer, spmm on a normalized adjacency) for EVERY dataset, because it accepts the
already-normalized WEIGHTED adjacency GDEM produces, and needs no DGL. So photo and arxiv are not exactly the
paper setting; arxiv's 3-layer batched DGL config is not applicable and is borrowed from photo. Datasets without an
original config borrow one (flagged untuned in the results).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DinkConfig:
    hid_units: int
    pre_lr: float
    pre_epochs: int
    ft_lr: float
    ft_epochs: int


ORIGINAL = {
    "cora": DinkConfig(512, 1e-3, 200, 1e-2, 200),
    "citeseer": DinkConfig(1536, 5e-4, 200, 1e-2, 200),
    "photo": DinkConfig(512, 1e-3, 500, 1e-2, 100),
}
BORROW = {                      # dataset -> dataset whose config is reused (untuned)
    "pubmed": "cora", "computers": "photo", "cs": "citeseer", "physics": "citeseer",
    "flickr": "photo", "ogbn-arxiv": "photo", "reddit": "photo", "ogbn-products": "photo",
}


def get_config(dataset: str):
    """returns (DinkConfig, source) with source 'original' or 'borrowed:<dataset>'"""
    if dataset in ORIGINAL:
        return ORIGINAL[dataset], "original"
    donor = BORROW[dataset]
    return ORIGINAL[donor], f"borrowed:{donor}"
