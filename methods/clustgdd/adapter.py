"""ClustGDD (Sun et al., KDD 2025, "Simple yet Effective Graph Distillation via Clustering") adapter.

Original code lives UNTOUCHED in ./original (HKBU-LAGAS/ClustGDD @ 60825c5). ClustGDD is GNN-free in the condensation: (1) propagate the features T steps (closed-form
GLS denoising, coefficient alpha); (2) train a small MLP on the labelled training nodes (validation labels pick the epoch) and take its logits for ALL nodes; (3) k-means those
logits into n_syn clusters over ALL nodes (MiniBatchKMeans for ogbn-arxiv); synthetic features = mean propagated feature of each cluster, synthetic label = argmax of the cluster
centre; (4) sparsify the normalised graph per class (effective-resistance lower bound x class probability, top rho of the edges), compress it with the cluster matrix
P^T A P (P column-normalised); (5) refine the synthetic features by gradient descent so an MLP trained on the real nodes also predicts the synthetic labels from them (validation
labels pick the epoch), X' = X' + beta * refinement; (6) A' = P^T A_norm P without its diagonal.
The training script runs everything (including evaluation GCNs) at import, so the adapter executes only its argparse definitions and drives the ORIGINAL ClustGDD methods
pretrained_clustering -> graph_sparse -> graph_compress -> graph_refusion in the order of ClustGDD.train(), skipping test_with_val. Glue (not authors' code):
  * data object: our graph in the authors' format. The authors' fixed splits are NOT used. The labelled nodes are data.distill_mask (every other label is replaced by 0 before
    ClustGDD sees it, tested); they are split class-stratified into TRAIN (1 - val_frac) and VALIDATION (val_frac, default 0.2, seeded by the distillation-set hash) because the
    original needs validation labels twice (MLP epoch selection, refinement epoch selection). idx_test (console print only) = the validation nodes.
  * budget: n_syn = int(r*N) -> reduction_rate (n_syn + 0.5)/#train so the original arithmetic gives exactly n_syn clusters (a cluster that ends up empty is reported).
  * features: the authors' loaders' space (row-normalised for Planetoid, + StandardScaler on train rows for ogbn-arxiv, StandardScaler for Flickr/Reddit), stored as feat_norm.
  * hyper-parameters: the authors' released scripts (main_transduct.sh / main_induct.sh) at the row whose native size is closest to n_syn (flagged borrowed unless within 10 %);
    the script's argparse defaults for datasets without a row (pubmed, photo, computers, cs, physics, products), flagged. The transductive agent is used for every dataset
    (the inductive agent imports a package path that does not exist in the repo).
  * output: A' = P^T A_norm P, zero diagonal (the original then adds self loops and normalises for its GCN; our evaluators do that), edge weights kept.
Reported, NOT fixed (DOCUMENTATION.md): paper Table 6 gamma differs from the scripts' --predcoe; KMeans without a seed (we seed numpy); np.eye(n)[labels] is a dense float64
N x n_syn matrix; the per-class sparsified graphs and their dense n_syn x n_syn compressions live on the GPU at once.
"""
from __future__ import annotations

import hashlib
import math
import time
import zlib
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
from .ratios import RATIO_DEFINITION, RATIOS, SETTINGS, TRAIN_SIZE, TUNED_TOL, feature_mode, nearest_row

HERE = Path(__file__).parent
ORIG = HERE / "original"
SCRIPT = ORIG / "train_clustgdd_transduct.py"
PARSE_MARK = "args = parser.parse_args()"
STUBS = ["ogb", "ogb.nodeproppred", "torch_sparse", "torch_scatter"]
ATTR_STUBS = {"torch_geometric.data": ["NeighborSampler"], "torch_geometric.utils": ["train_test_split_edges"]}
NAMES = ["clustgdd_agent_transduct"]
SCRIPT_KEYS = ("prop_num", "alpha", "preep", "frcoe", "sp_ratio", "postprop_num", "postep", "predcoe", "w1", "predropout", "hidden", "prewd")


def stratified_split(labels: np.ndarray, idx: np.ndarray, val_frac: float, rs: np.random.RandomState):
    """Class-stratified train/val split of the labelled nodes `idx`; every class with >= 2 nodes keeps at least one in each part."""
    tr, va = [], []
    for c in np.unique(labels[idx]):
        m = idx[labels[idx] == c]
        m = m[rs.permutation(len(m))]
        k = int(round(len(m) * val_frac)) if len(m) >= 2 else 0
        k = min(max(k, 1), len(m) - 1) if len(m) >= 2 else 0
        va += m[:k].tolist()
        tr += m[k:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va))


class Distiller(BaseDistiller):
    name = "clustgdd"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout); part of them used as validation labels"
    uses_gnn = False
    gnn_policy = "n/a"       # the condensation trains small MLPs only (no GNN); the authors' evaluation GCNs are not used

    # method_kwargs: val_frac=0.2, hparams={argparse name: value} (override), sp_type="attaw" (authors' default), cluster_minibatch
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def _hparams(self, ds, n_syn):
        base = {}
        if ds in SETTINGS:
            rr, nat = nearest_row(ds, n_syn)
            hp = dict(SETTINGS[ds][rr])
            near = abs(n_syn - nat) <= TUNED_TOL * n_syn
            src = {"source": f"main_{'induct' if ds in ('flickr', 'reddit') else 'transduct'}.sh {ds} reduction_rate={rr}", "native_n_syn": nat, "n_syn": n_syn,
                   "tuned": near, "borrowed": not near}
        else:
            hp = {}
            src = {"source": "argparse defaults of train_clustgdd_transduct.py (no row in the authors' scripts for this dataset)", "tuned": False, "borrowed": True,
                   "n_syn": n_syn}
        over = dict(self.method_kwargs.get("hparams", {}))
        hp.update(over)
        if over:
            src["overridden"] = sorted(over)
            src["tuned"] = False
        return hp, src

    def _guard_allocs(self, n, n_syn, E, nclass, sp_type):
        allocs = {"cluster_matrix_float64 (np.eye(n_syn)[cluster_labels], N x n_syn)": 8 * n * n_syn}
        if sp_type == "attaw":
            allocs["attaw edge-embedding gather (ebd[src].cpu(), E x C float32)"] = 4 * E * nclass
        return allocs

    def _condense(self, agent, args, gdata):
        """The authors' pipeline in the order of ClustGDD.train() (without its evaluation). Returns feat_syn, labels_syn, cluster_labels, adj_syn, time after clustering."""
        feat_syn, labels_syn, cluster_labels, adj_norm, features, adj, labels, target_feat, idx_tr, idx_va, ebd = agent.pretrained_clustering(gdata)
        t_pc = time.time()
        sparsed = agent.graph_sparse(adj_norm, ratio=args.sp_ratio, ebd=ebd, sp_type=args.sp_type)
        compressed, adj_syn = agent.graph_compress(cluster_labels, adj_norm, sparsed)
        feat_syn = agent.graph_refusion(target_feat, idx_tr, idx_va, labels, feat_syn, compressed, labels_syn)
        return feat_syn, labels_syn, cluster_labels, adj_syn, t_pc

    def distill_raw(self, data, ratio, seed):
        mk = self.method_kwargs
        ds = data.name
        n, d = data.num_nodes, data.x.size(1)
        n_syn = int(ratio * n)
        nclass = int(data.num_classes)
        dev = str(self.device)
        use_cuda = dev.startswith("cuda") and torch.cuda.is_available()
        device = ("cuda:" + dev.split(":")[1]) if (use_cuda and ":" in dev) else ("cuda:0" if use_cuda else "cpu")

        # ---- labelled nodes -> train / validation (the original needs both)
        lab_idx = data.distill_mask.nonzero(as_tuple=True)[0].numpy()
        labels_np = data.y.clone().numpy()
        labels_np[~data.distill_mask.numpy()] = 0                               # held-out labels never reach ClustGDD
        counts = np.bincount(labels_np[lab_idx], minlength=nclass)
        if (counts == 0).any():
            raise MethodConfigError(f"class(es) {np.nonzero(counts == 0)[0].tolist()} have no distillation node")
        val_frac = float(mk.get("val_frac", 0.2))
        rs = np.random.RandomState(zlib.crc32(f"{data.meta.get('distill_hash')}|{val_frac}".encode()) % (2 ** 31))
        idx_train, idx_val = stratified_split(labels_np, lab_idx, val_frac, rs)
        ntrain = len(idx_train)
        rate = (n_syn + 0.5) / ntrain
        hp, hp_src = self._hparams(ds, n_syn)

        # ---- guards: host matrices the original allocates that cannot fit the RAM at all (the rest is left to run and fail for real)
        ram = total_ram_bytes()
        E = int(data.edge_index.size(1))
        sp_type = mk.get("sp_type", "attaw")
        allocs = self._guard_allocs(n, n_syn, E, nclass, sp_type)
        guard = {"allocations_bytes": {k: int(v) for k, v in allocs.items()}, "ram_bytes": ram, "outcome": "fits"}
        for what, b in allocs.items():
            if ram is not None and b > ram:
                guard["outcome"] = "predicted_oom"
                raise PredictedMemoryError(f"PREDICTED by our guard, nothing was run: {what} needs {gib(b)} > the {gib(ram)} of RAM available here")

        # ---- data in the authors' format and space
        fmode = feature_mode(ds)
        tmask = torch.zeros(n, dtype=torch.bool); tmask[torch.as_tensor(idx_train)] = True
        finfo = fit_feature_norm(data.x.float(), fmode, tmask)
        feat = apply_feature_norm(data.x.float(), finfo).float().numpy()
        ei = data.edge_index
        adj_full = sp.csr_matrix((np.ones(ei.size(1)), (ei[0].numpy(), ei[1].numpy())), shape=(n, n))
        gdata = SimpleNamespace(feat_full=feat, adj_full=adj_full, labels_full=labels_np, idx_train=idx_train, idx_val=idx_val, idx_test=idx_val,
                                labels_train=labels_np[idx_train], labels_val=labels_np[idx_val], labels_test=labels_np[idx_val],
                                feat_train=feat[idx_train], nclass=nclass)

        np.random.seed(seed); torch.manual_seed(seed)
        import random
        random.seed(seed)
        t0 = time.time()
        with isolated_import(ORIG, NAMES, stubs=STUBS, attr_stubs=ATTR_STUBS) as mods:
            code = SCRIPT.read_text()
            assert code.count(PARSE_MARK) == 1
            sns = {"__name__": "clustgdd_script", "__file__": str(SCRIPT)}
            exec(compile(code.split(PARSE_MARK)[0], str(SCRIPT), "exec"), sns)      # argparse definitions + imports only
            argv = ["--dataset", ds, "--seed", str(seed), "--reduction_rate", repr(rate), "--sp_type", sp_type,
                    "--gpu_id", str(int(device.split(":")[1]) if device.startswith("cuda") else 0)]
            for k, v in hp.items():
                argv += [f"--{k}", str(v)]
            if "cluster_minibatch" in mk:
                argv += ["--cluster_minibatch", str(mk["cluster_minibatch"])]
            args = sns["parser"].parse_args(argv)
            agent = mods.clustgdd_agent_transduct.ClustGDD(gdata, args, device=device)
            assert agent.nnodes_syn == n_syn, (agent.nnodes_syn, n_syn)
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                feat_syn, labels_syn, cluster_labels, adj_syn, t_pc = self._condense(agent, args, gdata)
                t_end = time.time()
            adj_syn = adj_syn.detach().cpu()
            adj_syn = adj_syn.to_dense() if adj_syn.is_sparse else adj_syn
            sizes = np.bincount(cluster_labels.cpu().numpy(), minlength=n_syn)
            raw = {"x_syn": feat_syn.detach().cpu().float(), "y_syn": labels_syn.cpu().long(), "adj_syn": adj_syn, "feat_norm": finfo, "n_syn": n_syn,
                   "rate": rate, "hparams_used": {k: getattr(args, k) for k in SCRIPT_KEYS}, "hp_source": hp_src, "sp_type": sp_type,
                   "n_train": int(ntrain), "n_val": int(len(idx_val)), "val_frac": val_frac, "cluster_sizes": {"min": int(sizes.min()), "max": int(sizes.max()),
                   "empty": int((sizes == 0).sum())}, "feature_mode": fmode, "memory_guard": guard, "device": device,
                   "timing": {"pretrain_cluster_s": t_pc - t0, "sparsify_compress_refine_s": t_end - t_pc}, "seconds_total": time.time() - t0,
                   "log_tail": buf.getvalue()[-1200:]}
        return raw

    def to_pyg(self, raw, data):
        a = raw["adj_syn"]
        a = (a + a.t()) / 2 if not torch.allclose(a, a.t(), atol=1e-6) else a
        a.fill_diagonal_(0)
        ei = (a != 0).nonzero().t().contiguous()
        ew = a[ei[0], ei[1]]
        n = raw["x_syn"].size(0)
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=ei, edge_weight=ew, num_nodes=n)
        out.edge_weight_is_normalized = False
        out.edge_directed = False
        out.feat_norm = raw["feat_norm"]
        out.native_ratio = raw["rate"]
        cc = torch.bincount(out.y, minlength=int(data.num_classes)).tolist()
        out.clustgdd_info = {
            "reduction_rate_used": raw["rate"], "n_train": raw["n_train"], "n_val": raw["n_val"], "val_frac": raw["val_frac"], "sp_type": raw["sp_type"],
            "hparams": raw["hparams_used"], "hparams_source": raw["hp_source"], "hparams_tuned": None, "cluster_sizes": raw["cluster_sizes"],
            "class_counts_syn": cc, "classes_missing": [c for c, v in enumerate(cc) if v == 0], "feature_mode": raw["feature_mode"],
            "undirected_edges": int(ei.size(1) // 2), "edge_density": float(ei.size(1) / max(n * (n - 1), 1)), "edge_weight_min": float(ew.min()) if ew.numel() else None,
            "edge_weight_max": float(ew.max()) if ew.numel() else None, "isolated_nodes": int(n - torch.unique(ei).numel()), "memory_guard": raw["memory_guard"],
            "timing": raw["timing"], "seconds_total": raw["seconds_total"], "device_used": raw["device"],
            "variant": "ClustGDD transductive agent, attaw sparsification, no evaluation GNN"}
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.clustgdd_info, native_ratio=out.native_ratio)
        info.update(out.clustgdd_info, native_ratio=out.native_ratio)
        return out
