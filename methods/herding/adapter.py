"""Herding (Welling 2009) coreset baseline, as in GCond's `train_coreset.py` (ChandlerBang/GCond @ e0065cf; the Bonsai repo ships no such code).
Original selection class Herding is loaded unmodified from ./original/coreset/all_methods.py. Per class (budget by the authors' Base.generate_labels_syn), nodes are
picked greedily so the running mean of their EMBEDDINGS tracks the class mean; the embeddings are the log-softmax outputs of a 2-layer GCN trained on the FULL
graph (hidden 256, lr .01, wd 5e-4, 600 iterations, best validation loss). Output = the induced subgraph of the REAL graph on the selected nodes (real features in the
dataset's feature space, real labels; `loss_mask` not needed, every node is labelled). Glue deviations (flagged): candidates = ALL labelled distillation nodes (authors:
train nodes only); the GCN trains on 80% of them and picks the epoch on the other 20% (`val_frac`); held-out labels never reach it; GCN written with the shared
common/gnn.py GCN + sparse propagation instead of deeprobust. kwarg `embedding="propagated"` = untrained A_norm^2 X (cheap, a DEVIATION)."""
from __future__ import annotations

from .. import _coreset as C
from ..base import BaseDistiller

RATIO = ("PROJECT definition: n_syn = int(r * N), all N nodes. The authors' reduction_rate is a fraction of the (labelled) training nodes; the adapter passes "
         "(n_syn + .5) / #labelled so their budget code gives exactly n_syn nodes; per-class counts follow their rule (class share x rate, at least 1, largest class takes the rest).")


class Distiller(BaseDistiller):
    name = "herding"
    ratio_definition = RATIO
    ratios = {}
    setting = "transductive: induced subgraph on selected labelled nodes of the real graph"
    uses_gnn = True
    gnn_policy = "original"      # the embedding GCN of GCond's train_coreset.py (hyper-parameters as theirs, trained on the full graph)

    def distill_raw(self, data, ratio, seed):
        sel, info = C.select("Herding", data, ratio, self.method_kwargs, seed, self.device)
        return {"sel": sel, "info": info}

    def to_pyg(self, raw, data):
        out = C.to_pyg(raw["sel"], data)
        out.coreset_info = {**raw["info"], "variant": "Herding on GCond embeddings, induced real subgraph", "hparams_tuned": None}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.coreset_info); info.update(out.coreset_info)
        return out
