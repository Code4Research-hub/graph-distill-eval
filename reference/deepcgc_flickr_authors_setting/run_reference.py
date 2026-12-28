"""REFERENCE ONLY (not a main result): DeepCGC at the AUTHORS' Flickr setting -- the train sub-graph (44,625 nodes, all their labels), 446 nodes.
Our pipeline condenses the FULL graph and that fails with an empty cluster (see methods/deepcgc/DOCUMENTATION.md). One seed, CPU.
Run from the repo root: python reference/deepcgc_flickr_authors_setting/run_reference.py [seed]"""
import json, os, sys, time, types
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import torch
from torch_geometric.datasets import Flickr
from torch_geometric.utils import subgraph
from dataset_loader import load_dataset
from methods import get_method

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
real = load_dataset("flickr", verbose=False)
tr = Flickr(os.path.join(os.environ.get("GDE_DATA_ROOT", "data"), "flickr"))[0].train_mask
idx = tr.nonzero().flatten()
ei, _ = subgraph(tr, real.edge_index, relabel_nodes=True, num_nodes=real.num_nodes)
d = types.SimpleNamespace(name="flickr", x=real.x[idx], y=real.y[idx], edge_index=ei, distill_mask=torch.ones(len(idx), dtype=torch.bool),
                          num_nodes=len(idx), num_classes=real.num_classes, heldout_mask=torch.zeros(len(idx), dtype=torch.bool))
n_syn = 446                                                       # authors' ratio 0.01 of the 44,625 train nodes
t = time.time()
raw = get_method("deepcgc")(device="cpu").distill_raw(d, (n_syn + 0.5) / d.num_nodes, seed)
out = {k: raw[k] for k in ("budget", "class_counts", "ot_refreshes", "empty_clusters", "graph", "hp_source", "hparams", "last_losses", "seconds_distill")}
out.update(seed=seed, n_syn=n_syn, setting="authors' Flickr: train sub-graph, all its labels", wall_seconds=time.time() - t)
here = os.path.dirname(__file__)
json.dump(out, open(os.path.join(here, f"flickr_authors_setting_s{seed}.json"), "w"), indent=1, default=str)
torch.save({"x": raw["x_syn"], "y": raw["y_syn"], "adj": raw["adj"]}, os.path.join(here, f"flickr_authors_setting_s{seed}.pt"))
print("OK", out["graph"], "ot", out["ot_refreshes"])
