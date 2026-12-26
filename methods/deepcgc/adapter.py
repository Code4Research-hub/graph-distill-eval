"""DeepCGC (Gao et al., IEEE TKDE 2026, "DeepCGC: Unveiling the Deep Clustering Mechanism of Fast Graph Condensation") adapter.

Original code lives UNTOUCHED in ./original (repo XYGaoG/DeepCGC). Only the graph-generating variant (generate_adj=1) is run; DeepCGC-X
(identity adjacency, structure-free) is out of scope for the project.

DeepCGC is CGC with a learned relay: propagate H = A_norm^2 X (conv_graph), encode every node with an invertible NICE flow f, cluster each class
into its budget (faiss k-means at epoch 0, then Sinkhorn optimal-transport pseudo-labels every `update_iter` epochs after `warmup`), train f with
cross-entropy to the cluster pseudo-labels + a centroid-independence loss + a KL consistency loss under feature masking, take the class-wise
cluster means C = M Z, map them back with f^-1 (condensed H'), threshold cosine similarity into A' (get_adj) and solve X' in closed form
(get_feature). No GNN is trained and nothing is bi-level; it is gradient-trained, but only the small flow on N x d propagated features.
main.py is a script, so the adapter re-states its condensation lines (same order, same calls) and uses the ORIGINAL generate_labels_syn,
conv_graph, mask_gen, accumulate, NICE_OT_improve, gen_label, update_classifier, get_adj and get_feature. What the adapter does itself (glue):
  * data: the common PyG graph (all nodes' features and edges; labels of data.distill_mask only; every other label is replaced by 0 before
    DeepCGC sees it, and a test checks that scrambling them changes nothing). The authors' inductive Flickr/Reddit setting (condense the train
    sub-graph) is NOT used: transductive, like the other methods.
  * mask_gen: the authors' Cora/Citeseer branch pseudo-labels up to 5x|train| unlabelled nodes (their labels are 5 %/4 %). Here every node that
    is not held out is labelled (that branch would add nothing, and its torch.topk(k=5|train|) exceeds N and crashes), so the plain branch of
    mask_gen is used for every dataset (dataset_name 'generic'). Recorded as `pseudo_label_expansion: "not applicable"`.
  * feature space: the authors' own per dataset (raw features; standardised on arxiv/Reddit), stored as feat_norm.
  * budget: n_syn = int(r*N) -> rate n_syn/(#distillation nodes) -> original generate_labels_syn with dataset_name 'generic'.
  * hyper-parameters: the authors' yaml row of the closest native size of the same dataset (borrowed unless within 10 %), argparse defaults of
    main.py for datasets with no yaml (flagged); the GCN-evaluation entries are unused.
  * the two exit(0) calls of the original: gen_label exits when the OT step gives NaN or a class an empty cluster (hard argmax over a Sinkhorn
    plan), main.py exits when a == 0 (never happens: get_adj keeps the diagonal). The first is caught (SystemExit) and reported as NO_CONFIG with
    the class; nothing is repaired.
  * output: get_adj keeps the diagonal (cos(h,h)=1 > T), so the authors' graph carries a self-loop on every node. They are dropped in
    to_pyg (GCNConv adds a weight-1 self loop to a node without one, so the authors' own GCN is unaffected; GIN would count it twice).
Reported, NOT fixed (see DOCUMENTATION.md): get_feature uses three propagation steps where the paper says K = 2; the centroids are cluster
means (classifier weights are overwritten by update_classifier after epoch 0) rather than free parameters; KL uses reduction='mean'.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from common.features import apply_feature_norm, fit_feature_norm
from common.isolate import load_script_defs
from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from . import utils as U
from .ratios import AUTHOR_LOADER, RATIOS, RATIO_DEFINITION, feature_mode

HERE = Path(__file__).parent
ORIG = HERE / "original"
STUBS = ["gdown", "ogb", "ogb.nodeproppred"]            # imported at module level by scr/module.py, never used on our path
ATTR_STUBS = {"torch_geometric.datasets": ["CoraFull", "Reddit2", "Flickr", "Planetoid", "Reddit", "WikipediaNetwork"]}
NAMES = ["scr.utils", "scr.models", "scr.module"]


def _need_faiss():
    try:
        import faiss  # noqa: F401
    except ImportError as e:
        raise MethodConfigError("DeepCGC needs faiss (clustering_fast). Install it: pip install faiss-cpu") from e


class Distiller(BaseDistiller):
    name = "deepcgc"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"       # no GNN: parameter-free propagation + a small invertible MLP flow (not bi-level); the authors' GCN is evaluation only

    # method_kwargs: hparams={...KEYS} (overrides), feature_mode="auto|none|standard|row", n_dim, NICE_layer, NICE_transform_layer
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def distill_raw(self, data, ratio, seed):
        _need_faiss()
        n_syn = int(ratio * data.num_nodes)
        dev = torch.device(self.device)
        mode = self.method_kwargs.get("feature_mode", "auto")
        mode = feature_mode(data.name) if mode == "auto" else mode
        finfo = fit_feature_norm(data.x, mode, data.distill_mask)
        x = apply_feature_norm(data.x, finfo).float()
        train = data.distill_mask.clone()
        y = data.y.clone()
        y[~train] = 0                                           # held-out labels never reach DeepCGC
        counts = torch.bincount(y[train], minlength=data.num_classes)
        if int((counts == 0).sum()) > 0:
            raise MethodConfigError(f"class(es) {(counts == 0).nonzero().flatten().tolist()} have no distillation node; the original "
                                    f"generate_labels_syn would raise a KeyError")
        n_train = int(train.sum())
        t0 = time.time()
        with isolated_import(ORIG, NAMES, stubs=STUBS, attr_stubs=ATTR_STUBS) as m:
            ut, md = getattr(m, "scr.utils"), getattr(m, "scr.models")
            defs = load_script_defs(ORIG / "main.py", "args = parser.parse_args()")      # only the argparse part of the script
            defaults = U.parser_defaults(defs)
            hp, hp_src = U.resolve_hparams(data.name, n_syn, ORIG / "config", defaults, self.method_kwargs.get("hparams"))
            base = defs["parser"].parse_args([])
            np.random.seed(seed); torch.manual_seed(seed)
            a = SimpleNamespace(**vars(base))
            a.__dict__.update(hp, dataset_name="generic", ratio=(n_syn + 0.5) / n_train, num_class=int(data.num_classes),
                              device=str(dev), generate_adj=1)
            for k in ("n_dim", "NICE_layer", "NICE_transform_layer"):
                if k in self.method_kwargs:
                    setattr(a, k, self.method_kwargs[k])
            g = Data(x=x.to(dev), y=y.to(dev), edge_index=data.edge_index.to(dev), train_mask=train.to(dev))
            a, label_cond = ut.generate_labels_syn(a, g)
            budget = [int(b) for b in a.budget_cla]
            if min(budget) < 1 or sum(budget) != n_syn:
                raise MethodConfigError(f"class budget {budget} (sum {sum(budget)}) cannot realise n_syn={n_syn}; the largest class "
                                        f"takes the remainder in the original allocation")
            if any(b > c for b, c in zip(budget, counts.tolist())):
                raise MethodConfigError(f"a class has fewer labelled nodes {counts.tolist()} than its budget {budget}")
            H = ut.conv_graph(a, g)
            H, cls_mask = ut.mask_gen(a, H, g)                  # plain branch (see module docstring)
            slide_cla, class_table = ut.accumulate(a.budget_cla)
            model = md.NICE_OT_improve(a, H.shape[1], a.n_dim, len(label_cond), num_coupling_layers=a.NICE_layer,
                                       m_layers=a.NICE_transform_layer).to(dev)
            ce = nn.CrossEntropyLoss()
            opt = torch.optim.Adam(model.parameters(), lr=a.lr_ot, weight_decay=a.weight_decay_ot)
            F = torch.nn.functional
            n_ot, last = 0, {}
            try:
                for epoch in range(int(a.ot_epochs)):
                    if epoch == 0:
                        Y, M, pmask = ut.gen_label(a, g, H, model, cls_mask, slide_cla, "kmeans", class_table)
                    elif epoch >= a.warmup and (epoch - a.warmup) % a.update_iter == 0:
                        Y, M, pmask = ut.gen_label(a, g, H, model, cls_mask, slide_cla, "OT", class_table)
                        n_ot += 1
                    model.train()
                    Z = model(H)
                    out = model.predict(Z)
                    loss = ce(out[pmask] / a.temperature, Y[pmask])
                    H_aug, _ = ut.mask_feature(H, p=a.noise_level)
                    out_aug = model.predict(model(H_aug))
                    target = torch.softmax(out.detach(), dim=-1)
                    pred = F.log_softmax(out_aug, dim=-1)
                    loss_kl = F.kl_div(pred, target) * a.delta
                    C = torch.spmm(M, Z.to(dev))
                    P = F.normalize(C, dim=-1, p=2)
                    loss_ind = ((P @ P.t()) - torch.eye(len(P)).to(dev)).pow(2).mean() * a.sigma
                    loss = loss + loss_kl + loss_ind
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    last = {"loss": float(loss), "loss_kl": float(loss_kl), "loss_ind": float(loss_ind)}
                    if epoch > 0:
                        model = ut.update_classifier(a, model, H, M)
            except SystemExit as e:                              # the original's exit(0) in gen_label: an empty cluster after the OT step
                raise MethodConfigError("DeepCGC aborted in the original's gen_label (exit(0)): the optimal-transport step produced NaN or left a class "
                                        f"with an empty cluster (budget {budget}); the original would end silently without a graph. "
                                        f"Epoch {epoch}, OT refreshes so far {n_ot}.") from e
            model.eval()
            Z = model(H)
            C = torch.spmm(M, Z.to(dev))
            h = model.inverse(C).detach()
            rows = torch.unique(M.coalesce().indices()[0]).numel()
            adj = ut.get_adj(h, a.adj_T)
            xs = ut.get_feature(adj, h, a.alpha)
        stats = U.graph_stats(adj.cpu(), h.cpu())
        if not torch.isfinite(xs).all():
            raise MethodConfigError("closed-form X' contains non-finite values (singular system in get_feature); not repaired")
        return {"x_syn": xs.detach().cpu(), "y_syn": label_cond.cpu(), "adj": adj.cpu(), "feat_norm": finfo, "hparams": hp,
                "hp_source": hp_src, "n_syn": n_syn, "budget": budget, "class_counts": counts.tolist(),
                "empty_clusters": int(n_syn - rows), "ot_refreshes": n_ot, "last_losses": last,
                "ot_epochs": int(a.ot_epochs), "graph": stats, "seconds_distill": time.time() - t0, "feature_mode": mode,
                "author_loader": data.name in AUTHOR_LOADER, "native_ratio": float(a.ratio), "rate_over_distill_nodes": float(a.ratio),
                "n_dim": int(a.n_dim)}

    def to_pyg(self, raw, data):
        adj = raw["adj"]
        off = adj - torch.diag(torch.diag(adj))                  # drop the authors' diagonal (see module docstring)
        ei = off.nonzero(as_tuple=False).t().contiguous()
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei, num_nodes=adj.size(0))
        out.edge_weight_is_normalized = False        # binary adjacency; GCNConv normalises it (as the authors' evaluation does)
        out.edge_directed = False
        # X' is the UN-propagated input (A'^K X' ~ H'), the space of the real X: no propagation of the real features at evaluation
        out.feat_norm = {**raw["feat_norm"], "gcf_hops": 0}
        out.method_hparams = raw["hparams"]
        out.deepcgc_info = {"hparams": raw["hparams"], "hparams_tuned": raw["hp_source"]["tuned"], "hparams_source": raw["hp_source"],
                            "feature_mode": raw["feature_mode"], "feature_mode_is_authors": raw["author_loader"],
                            "class_budget": raw["budget"], "distill_class_counts": raw["class_counts"],
                            "empty_clusters": raw["empty_clusters"], "ot_refreshes": raw["ot_refreshes"], "ot_epochs": raw["ot_epochs"],
                            "last_losses": raw["last_losses"], "graph": raw["graph"], "no_edges": raw["graph"]["undirected_edges"] == 0,
                            "pseudo_label_expansion": "not applicable (all non-held-out nodes are labelled)",
                            "variant": "DeepCGC with graph generation (generate_adj=1): NICE flow + class-wise k-means/OT clustering",
                            "propagation_steps_in_get_feature": 3, "paper_K": 2, "self_loops_dropped": raw["graph"]["self_loops_in_original_output"],
                            "seconds_distill": raw["seconds_distill"], "n_dim": raw["n_dim"]}
        out.native_ratio = raw["native_ratio"]
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.deepcgc_info, native_ratio=out.native_ratio)
        info.update(out.deepcgc_info, native_ratio=out.native_ratio)
        return out
