"""GCond (Jin et al., ICLR 2022, "Graph Condensation for Graph Neural Networks") adapter, structured variant (GCond, not GCond-X).

Original code lives UNTOUCHED in ./original (ChandlerBang/GCond @ e0065cf). GCond learns n_syn synthetic nodes (features, initialised from real nodes of the same class)
and a feature-to-edge generator PGE (an MLP on node-pair features, symmetrised, sigmoid, zero diagonal) so that gradients of a GNN on the synthetic graph match
those on the real graph, class by class (neighbour-sampled real mini-batches of the class' training nodes), bi-level: inner loop trains the GNN on the synthetic graph.
The released train script runs `agent.train()` with evaluation GNNs inside; the adapter executes only the script's argparse definitions, builds the data object the
authors' `Transd2Ind` class makes, runs the ORIGINAL `GCond.train(verbose=False)` (no evaluation) and then the authors' own `pge.inference(feat_syn)` (what their
test_with_val feeds to the GCN). Glue (not authors' code):
  * data: our graph in the authors' format; labelled nodes = data.distill_mask (all other labels are replaced by 0 before GCond sees them, tested); GCond needs NO
    validation labels for the condensation (only its evaluation does), so there is no train/val carve-out; idx_val = idx_test = a few distillation nodes (unused).
  * budget: n_syn = int(r*N) -> reduction_rate (n_syn + .5)/#labelled; the authors' class rule then gives exactly n_syn nodes.
  * features: the authors' loaders' space (row-normalised for Planetoid; StandardScaler on the labelled rows for ogbn-arxiv/Flickr/Reddit), stored as feat_norm.
  * hyper-parameters: scripts/run_main.sh at the row whose native size is closest to n_syn (borrowed unless within 10%); datasets without a row use the Cora row
    (pubmed, photo, computers, cs, physics) or the ogbn-arxiv row (ogbn-products), flagged. ONE agent (the transductive one) for every dataset; the authors ran Flickr and
    Reddit with the inductive script on the train sub-graph (outer=10, inner=1, SGC-multi for Flickr): those three settings are not available in the transductive agent.
  * torch_sparse / torch_geometric NeighborSampler stand-ins: glue.py (the original calls the removed PyG class).
  * output: adj_syn = pge.inference(feat_syn) as the authors test it (dense, values in (0,1), zero diagonal) -> every entry > `epsilon` becomes an edge with its weight.
    Default epsilon = 0 (dense, as their GCN test); the authors' cross-architecture test thresholds at 0.05 (Cora, Citeseer) / 0.01 (others): kwarg `epsilon`.
Reported, NOT fixed: PGE builds all n_syn^2 index pairs on the host (python itertools.product) and an (n_syn^2 x 2d) float tensor on the GPU per forward, so the cost grows
with n_syn^2 (ogbn-arxiv 3%: n_syn = 5,080 -> 26 GB for one tensor; Reddit 3% and ogbn-products far more); cost per epoch = outer x #classes sampled gradient matches.
"""
from __future__ import annotations

import contextlib
import io
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse as sp
from torch_geometric.data import Data

from common.features import apply_feature_norm, fit_feature_norm
from common.ram import PredictedMemoryError, gib, total_ram_bytes
from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from .glue import NeighborSampler, gcond_environment
from .ratios import FALLBACK, RATIO_DEFINITION, RATIOS, SETTINGS, TUNED_TOL, TRAIN_SIZE, feature_mode, native_n_syn, nearest_row

HERE = Path(__file__).parent
ORIG = HERE / "original"
SCRIPT = ORIG / "train_gcond_transduct.py"
PARSE_MARK = "args = parser.parse_args()"
STUBS = ["ogb", "ogb.nodeproppred", "torchvision"]
ATTR_STUBS = {"torch_geometric.utils": ["train_test_split_edges"]}
NAMES = ["gcond_agent_transduct", "utils"]
HP_KEYS = ("nlayers", "sgc", "lr_feat", "lr_adj", "lr_model", "epochs", "inner", "outer", "hidden", "dis_metric", "dropout", "weight_decay")
AUTHORS_EPSILON = {"cora": 0.05, "citeseer": 0.05}      # tester_other_arcs.py / test_other_arcs.py (cross-architecture test); 0.01 for the rest


class Distiller(BaseDistiller):
    name = "gcond"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive agent for all datasets; labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = True
    gnn_policy = "original"       # bi-level: the original loop trains its own SGC/GCN on the synthetic graph (authors' models, not common/gnn.py)

    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def _hparams(self, ds, n_syn):
        src_ds, why = (ds, None) if ds in SETTINGS else FALLBACK[ds]
        rr, nat = nearest_row(src_ds, n_syn)
        hp = dict(SETTINGS[src_ds][rr])
        if ds in SETTINGS:
            near = abs(n_syn - nat) <= TUNED_TOL * n_syn
            src = {"source": f"scripts/run_main.sh {ds} r={rr}", "native_n_syn": nat, "tuned": near, "borrowed": not near}
        else:
            src = {"source": f"no row for {ds} in the authors' scripts: {why} (r={rr}, native n_syn {nat})", "native_n_syn": nat, "tuned": False, "borrowed": True}
        over = dict(self.method_kwargs.get("hparams", {}))
        hp.update(over)
        if over:
            src["overridden"] = sorted(over); src["tuned"] = False
        src["n_syn"] = n_syn
        return hp, src

    def distill_raw(self, data, ratio, seed):
        mk = self.method_kwargs
        ds = data.name
        n, d = data.num_nodes, data.x.size(1)
        n_syn = int(ratio * n)
        nclass = int(data.num_classes)
        dev = str(self.device)
        use_cuda = dev.startswith("cuda") and torch.cuda.is_available()
        device = ("cuda:" + dev.split(":")[1]) if (use_cuda and ":" in dev) else ("cuda:0" if use_cuda else "cpu")

        idx_train = data.distill_mask.nonzero(as_tuple=True)[0].numpy()
        labels_np = data.y.clone().numpy()
        labels_np[~data.distill_mask.numpy()] = 0                                # held-out labels never reach GCond
        counts = np.bincount(labels_np[idx_train], minlength=nclass)
        if (counts == 0).any():
            raise MethodConfigError(f"class(es) {np.nonzero(counts == 0)[0].tolist()} have no distillation node")
        rate = (n_syn + 0.5) / len(idx_train)
        hp, hp_src = self._hparams(ds, n_syn)

        # ---- guard: the one host array that cannot fit at all (PGE's index pairs, 2 x n_syn^2 int64); GPU use is left to run
        ram = total_ram_bytes()
        pge_idx = 16 * n_syn * n_syn
        gpu_embed = 4 * n_syn * n_syn * 2 * d
        guard = {"allocations_bytes": {"PGE edge_index (2 x n_syn^2 int64, host)": int(pge_idx)}, "pge_edge_embed_gpu_bytes_per_forward": int(gpu_embed),
                 "ram_bytes": ram, "outcome": "fits"}
        if ram is not None and pge_idx > ram:
            guard["outcome"] = "predicted_oom"
            raise PredictedMemoryError(f"PREDICTED by our guard, nothing was run: GCond's PGE index of all n_syn^2 pairs needs {gib(pge_idx)} > the {gib(ram)} of RAM available here")

        fmode = feature_mode(ds)
        tmask = torch.zeros(n, dtype=torch.bool); tmask[torch.as_tensor(idx_train)] = True
        finfo = fit_feature_norm(data.x.float(), fmode, tmask)
        feat = apply_feature_norm(data.x.float(), finfo).float().numpy()
        ei = data.edge_index
        adj = sp.csr_matrix((np.ones(ei.size(1)), (ei[0].numpy(), ei[1].numpy())), shape=(n, n))
        few = idx_train[: min(64, len(idx_train))]                                # idx_val / idx_test only feed the authors' evaluation, which is not run
        dpr = SimpleNamespace(adj=adj, features=feat, labels=labels_np, idx_train=idx_train, idx_val=few, idx_test=few)

        np.random.seed(seed); torch.manual_seed(seed); random.seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
        t0 = time.time()
        with gcond_environment(), isolated_import(ORIG, NAMES, stubs=STUBS, attr_stubs=ATTR_STUBS) as mods:
            code = SCRIPT.read_text()
            assert code.count(PARSE_MARK) == 1
            sns = {"__name__": "gcond_script", "__file__": str(SCRIPT)}
            exec(compile(code.split(PARSE_MARK)[0], str(SCRIPT), "exec"), sns)      # argparse definitions + imports only
            argv = ["--dataset", ds, "--seed", str(seed), "--reduction_rate", repr(rate)]
            for k, v in hp.items():
                argv += [f"--{k}", str(v)]
            args = sns["parser"].parse_args(argv)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                tdata = mods.utils.Transd2Ind(dpr, keep_ratio=1.0)
                # class budget before building the (n_syn^2) PGE: the authors' rule must be satisfiable
                probe = SimpleNamespace(args=args)
                mods.gcond_agent_transduct.GCond.generate_labels_syn(probe, tdata)
                over = {c: (k, int(counts[c])) for c, k in probe.num_class_dict.items() if k > counts[c]}
                if over or sum(probe.num_class_dict.values()) != n_syn:
                    raise MethodConfigError(f"class budget impossible (class: (asked, available)) {over}; total {sum(probe.num_class_dict.values())} vs {n_syn}")
                agent = mods.gcond_agent_transduct.GCond(tdata, args, device=device)
                assert agent.nnodes_syn == n_syn, (agent.nnodes_syn, n_syn)
                t_init = time.time()
                agent.train(verbose=False)
                t_end = time.time()
            feat_syn = agent.feat_syn.detach()
            adj_syn = agent.pge.inference(feat_syn).detach().cpu()                  # exactly what the authors' test_with_val feeds to the GCN
            loops = mods.gcond_agent_transduct.get_loops(args)
            hp_used = {k: getattr(args, k) for k in HP_KEYS}
            raw = {"x_syn": feat_syn.cpu().float(), "y_syn": agent.labels_syn.cpu().long(), "adj_syn": adj_syn, "feat_norm": finfo, "n_syn": n_syn, "rate": rate,
                   "hparams_used": hp_used, "hp_source": hp_src, "loops_outer_inner": list(loops), "n_labelled": int(len(idx_train)), "feature_mode": fmode,
                   "class_budget": {int(c): int(k) for c, k in probe.num_class_dict.items()}, "memory_guard": guard, "device": device,
                   "timing": {"init_s": t_init - t0, "train_s": t_end - t_init}, "seconds_total": time.time() - t0, "log_tail": buf.getvalue()[-800:]}
        return raw

    def to_pyg(self, raw, data):
        a = raw["adj_syn"].clone()
        a.fill_diagonal_(0)
        eps = self.method_kwargs.get("epsilon", 0.0)
        if eps == "authors":
            eps = AUTHORS_EPSILON.get(data.name, 0.01)
        ei = (a > eps).nonzero().t().contiguous()
        ew = a[ei[0], ei[1]]
        n = raw["x_syn"].size(0)
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei, edge_weight=ew, num_nodes=n)
        out.edge_weight_is_normalized = False
        out.edge_directed = False
        out.feat_norm = raw["feat_norm"]
        out.native_ratio = raw["rate"]
        cc = torch.bincount(out.y, minlength=int(data.num_classes)).tolist()
        out.gcond_info = {
            "reduction_rate_used": raw["rate"], "n_labelled": raw["n_labelled"], "hparams": raw["hparams_used"], "hparams_source": raw["hp_source"], "hparams_tuned": None,
            "loops_outer_inner_used": raw["loops_outer_inner"], "class_budget": raw["class_budget"], "class_counts_syn": cc,
            "classes_missing": [c for c, v in enumerate(cc) if v == 0], "feature_mode": raw["feature_mode"], "epsilon": float(eps), "epsilon_authors_cross_arch": AUTHORS_EPSILON.get(data.name, 0.01),
            "undirected_edges": int(ei.size(1) // 2), "edge_density": float(ei.size(1) / max(n * (n - 1), 1)),
            "edge_weight_min": float(ew.min()) if ew.numel() else None, "edge_weight_max": float(ew.max()) if ew.numel() else None,
            "isolated_nodes": int(n - torch.unique(ei).numel()), "memory_guard": raw["memory_guard"], "timing": raw["timing"], "seconds_total": raw["seconds_total"],
            "device_used": raw["device"], "variant": "GCond (structured; transductive agent, train(verbose=False), no evaluation GNN)"}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.gcond_info, native_ratio=out.native_ratio)
        info.update(out.gcond_info, native_ratio=out.native_ratio)
        return out
