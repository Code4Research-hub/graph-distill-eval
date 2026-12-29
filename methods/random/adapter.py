"""Random coreset baseline of GCond (`train_coreset.py --method random`; class `Random` of ChandlerBang/GCond coreset/all_methods.py, loaded unmodified from
../herding/original). Per class (the authors' budget rule), a random permutation of the labelled nodes, first `cnt` kept; output = induced real subgraph on them
(real features/labels). No GNN, no embeddings. Same budget/candidate glue as Herding (see methods/herding/adapter.py). Bonsai's paper describes the same baseline."""
from __future__ import annotations

from .. import _coreset as C
from ..base import BaseDistiller
from ..herding.adapter import RATIO


class Distiller(BaseDistiller):
    name = "random"
    ratio_definition = RATIO
    ratios = {}
    setting = "transductive: induced subgraph on randomly selected labelled nodes of the real graph"
    uses_gnn = False
    gnn_policy = "n/a"

    def distill_raw(self, data, ratio, seed):
        sel, info = C.select("Random", data, ratio, self.method_kwargs, seed, self.device)
        return {"sel": sel, "info": info}

    def to_pyg(self, raw, data):
        out = C.to_pyg(raw["sel"], data)
        out.coreset_info = {**raw["info"], "variant": "Random per class, induced real subgraph", "hparams_tuned": None}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.coreset_info); info.update(out.coreset_info)
        return out
