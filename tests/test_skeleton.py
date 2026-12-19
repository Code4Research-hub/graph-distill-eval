"""Run: python -m pytest tests -q   (or python tests/test_skeleton.py)
Uses Cora/Photo from the real loader and a throwaway dummy method (random node subset)."""
import os, sys, tempfile, textwrap
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dataset_loader import (load_dataset, UnknownDatasetError, SplitError, make_random_split)
import methods


def test_node_modes():
    h1 = load_dataset("cora", verbose=False)                       # default heldout
    h2 = load_dataset("cora", verbose=False, seed=5)               # run seed must not matter
    assert h1.node_mode == "heldout" and torch.equal(h1.heldout_mask, h2.heldout_mask)
    assert h1.meta["heldout_hash"] == h2.meta["heldout_hash"]
    assert not (h1.heldout_mask & h1.distill_mask).any() and (h1.heldout_mask | h1.distill_mask).all()
    assert abs(int(h1.heldout_mask.sum()) / h1.num_nodes - 0.2) < 0.01
    assert not hasattr(h1, "train_mask")
    a = load_dataset("cora", node_mode="all", verbose=False)
    assert a.distill_mask.all() and not a.heldout_mask.any()
    s = load_dataset("cora", node_mode="split", verbose=False)
    assert int(s.distill_mask.sum()) == 140 and int(s.heldout_mask.sum()) == 1500
    for c in range(h1.num_classes):                                # every class visible to distillation
        assert (h1.distill_mask & (h1.y == c)).any()


def test_unknown_dataset():
    try:
        load_dataset("coraa")
    except UnknownDatasetError as e:
        assert "cora" in str(e)
    else:
        raise AssertionError


def test_public_split_rejected_for_photo():
    try:
        load_dataset("photo", split="public")
    except SplitError:
        return
    raise AssertionError


def test_random_split_is_disjoint_and_seeded():
    y = torch.randint(0, 5, (1000,))
    a = make_random_split(y, seed=1); b = make_random_split(y, seed=1)
    assert all(torch.equal(i, j) for i, j in zip(a, b))
    assert not (a[0] & a[1]).any() and not (a[0] & a[2]).any() and not (a[1] & a[2]).any()


def test_pipeline_with_dummy_method():
    from methods.base import BaseDistiller
    from torch_geometric.data import Data
    from torch_geometric.utils import subgraph

    class Dummy(BaseDistiller):
        name = "dummy"; ratio_definition = "kept nodes / all nodes"
        def distill_raw(self, data, ratio, seed):
            k = max(1, int(ratio * data.num_nodes))
            idx = torch.randperm(data.num_nodes)[:k]
            ei, _ = subgraph(idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
            return data.x[idx], ei, data.y[idx]
        def to_pyg(self, raw, data):
            return Data(x=raw[0], edge_index=raw[1], y=raw[2])

    d = load_dataset("cora")
    out, info = Dummy(device="cpu").run(d, 0.1, seed=0)
    assert info["status"] == "ok" and out.meta["num_nodes"] == 270
    assert out.meta["orig_num_nodes"] == 2708 and d.meta["num_edges"] == 5278


def test_registry_ignores_template():
    assert "_template" not in methods.list_methods()


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
