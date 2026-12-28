"""Minimal stand-in for `torch_sparse` (SparseTensor + matmul), used ONLY when the real package is not installed (it needs wheels that are not on
Kaggle by default). The original Bonsai code touches exactly this much of it on the condensation path: WL_Distance2 builds
SparseTensor(row, col, value, sparse_sizes) and multiplies it with the feature matrix through torch_sparse.matmul. model.py (the authors' GCN, not
used here) only needs the module to import."""
import types

import torch


class SparseTensor:
    def __init__(self, row=None, col=None, value=None, sparse_sizes=None, **_):
        self.mat = torch.sparse_coo_tensor(torch.stack([row, col]), value, tuple(sparse_sizes)).coalesce()

    def sizes(self):
        return list(self.mat.shape)

    def __matmul__(self, x):
        return torch.sparse.mm(self.mat, x)


def matmul(src, other, reduce="sum"):
    assert reduce == "sum"
    return torch.sparse.mm(src.mat, other)


def make_module():
    m = types.ModuleType("torch_sparse")
    m.SparseTensor, m.matmul = SparseTensor, matmul
    return m
