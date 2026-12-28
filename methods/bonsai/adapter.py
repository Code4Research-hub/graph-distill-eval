"""Bonsai (Gupta et al., ICLR 2025, "Bonsai: Gradient-free Graph Condensation for Node Classification") adapter.

Original code lives UNTOUCHED in ./original (idea-iitd/Bonsai, commit 85ff7f7). Bonsai does NOT synthesise nodes: it SELECTS real nodes. It embeds every
labelled node's computation tree with a parameter-free WL pass (D^-1 (A+I) D^-1 X), keeps the feature columns a decision tree uses, finds for every
tree its k nearest trees (reverse-kNN), orders the trees by greedy max-coverage (CELF), and adds exemplar trees (a node, its neighbours and the edges
among them) in that order while a MEMORY BUDGET IN BYTES lasts. The condensed graph is the union of the selected ego networks, pruned by personalised
PageRank, plus a class-proportion correction. No GNN is trained and nothing is bi-level.

main() in main.py is a monolith (argparse, loading, condensation, then GCN training), so the adapter re-states its condensation lines in the same
order and calls the ORIGINAL functions for every step. What the adapter does itself (glue):
  * data: the common PyG graph; `train` = the distillation nodes (labels of data.distill_mask only; every other label is replaced by 0 before
    Bonsai sees it, and a test scrambles them). The authors' own split (train = 56 % of the nodes, val 24 %, test 20 %) is NOT used. Held-out nodes can
    be neighbours inside the selected ego networks: their features and edges are in the output (the graph is transductive), their labels are not
    (`loss_mask` is False there; evaluators train on the labelled nodes only, which is Bonsai's own protocol: loss on `target` nodes).
  * budget (the one real decision): see ratios.py and DOCUMENTATION.md. Default `budget="nodes"`: the project's n_syn = int(r*N) is the control; the
    adapter searches Bonsai's own byte budget `target_size_frac` so that the ORIGINAL algorithm returns about n_syn nodes (requested vs achieved is
    recorded; Bonsai selects whole ego networks and corrects class proportions, so n_syn is not exact). `budget="bytes"`: r IS Bonsai's
    target_size_frac, i.e. the authors' native meaning, and the node count is whatever comes out.
  * features: raw features in, as in the authors' code (decision tree + WL on raw x); the stored x is the standardised/raw feature of the selected
    nodes restricted to the selected columns, and `feat_norm` (mode, stats fitted on ALL rows as the authors' StandardScaler, `cols`) lets the real
    graph be put in the same space. The authors' StandardScaler call would crash if the tree used fewer columns than the scaler was fitted on; the
    adapter applies the same statistics per column (identical numbers where the original runs).
  * torch_sparse (WL_Distance2, model.py) is replaced by a 20-line shim only if it is not installed; tensorboardX is stubbed (used for GCN training only).
Reported, NOT fixed (DOCUMENTATION.md): the released code differs from the paper's PPR step (one pass to the same node count, no knee point, no refill);
'pubmed' misses the code's `PubMed` spelling and takes the binary-feature branch; byte accounting; memory of the dense WL distance matrix.
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_array
from torch_geometric.data import Data

from common.features import apply_feature_norm, fit_feature_norm
from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from .ratios import AUTHOR_DATASETS, DTYPE, FEATURE_BRANCH, RATIO_DEFINITION, RATIOS, SAINT

HERE = Path(__file__).parent
ORIG = HERE / "original"
STUBS = ["tensorboardX", "tqdm"]                              # tensorboardX: GCN-training logs only; tqdm is only a progress bar
NAMES = ["main"]
PEAK_FACTOR = 2.2    # measured by the coordinator on 12,000 float32 rows (4 cores, n_jobs=20): peak memory ~2.2x the distance matrix; informational


class PredictedMemoryError(MemoryError):
    """Raised by OUR guard before the original runs (oom_type PredictedMemoryError); a real allocation failure stays a plain MemoryError."""


def total_ram_bytes():
    """RAM this process can use at most: the smaller of the machine's MemTotal and a container (cgroup v2/v1) limit."""
    cands = []
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                cands.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 1 << 60:
                cands.append(int(v))
        except OSError:
            pass
    return min(cands) if cands else None


def _torch_sparse():
    try:
        import torch_sparse  # noqa: F401
        return False
    except ImportError:
        from .shim_torch_sparse import make_module
        sys.modules["torch_sparse"] = make_module()
        return True


class Distiller(BaseDistiller):
    name = "bonsai"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"       # gradient-free; the authors' GCN is evaluation only

    # method_kwargs: budget="nodes"|"bytes", k=5 (reverse-kNN), rknn_sample_frac=None (authors' optional sampling, 0<f<1), max_search=14
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction (of all nodes, or of the dense byte size with budget='bytes'), got {ratio}")

    def distill_raw(self, data, ratio, seed):
        shim = _torch_sparse()
        try:
            return self._distill(data, ratio, seed, shim)
        finally:
            if shim:
                sys.modules.pop("torch_sparse", None)

    def _distill(self, data, ratio, seed, shim):
        import networkx as nx
        budget_mode = self.method_kwargs.get("budget", "nodes")
        if budget_mode not in ("nodes", "bytes"):
            raise MethodConfigError("budget must be 'nodes' (project rule, default) or 'bytes' (Bonsai's native meaning)")
        k = int(self.method_kwargs.get("k", 5))
        frac_sample = self.method_kwargs.get("rknn_sample_frac")
        ds = data.name
        n, nfeat_orig = data.num_nodes, data.x.size(1)
        n_syn = int(ratio * n)
        train_mask = data.distill_mask.clone()
        y = data.y.clone()
        y[~train_mask] = 0                                    # held-out labels never reach Bonsai
        counts = torch.bincount(y[train_mask], minlength=data.num_classes)
        if int((counts == 0).sum()) > 0:
            raise MethodConfigError(f"class(es) {(counts == 0).nonzero().flatten().tolist()} have no distillation node")
        t0 = time.time()
        np.random.seed(seed); torch.manual_seed(seed)
        with isolated_import(ORIG, NAMES, stubs=STUBS) as mods:
            m = mods["main"] if isinstance(mods, dict) else getattr(mods, "main")
            dd = Data(x=data.x.float(), y=y, edge_index=data.edge_index)     # the authors' `data` (no copies: nothing below changes x in place)
            row, col = dd.edge_index.numpy()
            adj = coo_array((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
            m.ADJ = adj
            size_full = m.size(n, dd.edge_index.shape[1], nfeat_orig, DTYPE.get(ds, "float"))
            train = np.array(sorted(train_mask.nonzero().flatten().tolist()))
            train_set = set(train.tolist())
            ntrain = len(train)
            rows = ntrain if frac_sample is None else min(max(int(float(frac_sample) * ntrain), 1), ntrain)
            est = rows * ntrain * dd.x.element_size()          # bytes of the distance matrix ALONE (what the original allocates)
            ram = total_ram_bytes()
            guard = {"matrix_shape": [rows, len(train)], "matrix_bytes_estimate": int(est), "ram_bytes": ram, "peak_factor_observed": PEAK_FACTOR,
                     "peak_bytes_estimate": int(est * PEAK_FACTOR), "outcome": "fits"}
            gb = lambda b: f"{b / 2**30:.1f} GiB" if b >= 2**30 else f"{b / 2**20:.2f} MiB"
            if ram is not None and est > ram:
                guard["outcome"] = "predicted_oom"
                raise PredictedMemoryError(f"PREDICTED by our guard, nothing was run: the distance matrix {rows}x{ntrain} float32 alone needs "
                                           f"{gb(est)} > the {gb(ram)} of RAM available here; the original would fail at pairwise_distances "
                                           f"(sampled variant: method_kwargs rknn_sample_frac)")
            m.GLOBAL_FEATS = dd.x
            m.GLOBAL_NEIGHBORS_DICT = m.build_neighborhood_dict_sparse()
            wl = m.compute_wl_representations(dd.x, adj)[train]
            wl, features_used = m.transform_features_with_tree(dd, wl, train)
            dd.x = dd.x[:, features_used]
            m.GLOBAL_FEATS = dd.x
            nfeats = len(features_used)
            branch = FEATURE_BRANCH.get(ds, "binary")
            if branch == "binary":
                m.FEAT_MULTIPLIER = 1
                m.FEAT_LEN = [dd.x[i].sum().item() for i in range(n)]
            elif branch == "nnz":                            # flickr (the authors' multiplier 2)
                m.FEAT_MULTIPLIER = 2
                m.FEAT_LEN = [int(torch.where(dd.x[i] == 0, 0, 1).sum().item()) for i in range(n)]
            else:                                            # dense floats: arxiv, reddit (and products, borrowed)
                m.FEAT_MULTIPLIER = 2
                m.FEAT_LEN = defaultdict(lambda: nfeats)
            ntrain = len(train)
            try:
                wl_dist, sampled = m.repr_to_dist(wl, frac_to_sample=1 if frac_sample is None else float(frac_sample))
            except MemoryError as e:
                raise MemoryError(f"HIT: pairwise_distances failed for the {rows}x{ntrain} matrix (estimate {gb(est)}, peak ~{PEAK_FACTOR}x, "
                                  f"RAM {gb(ram) if ram else '?'}): {e}") from e
            sorted_nodes = m.dist2rknn_sorting(wl_dist, sampled, k)
            del wl_dist
            t_rank = time.time() - t0

            def select(target):
                return m.rknn_sorted2budget_select_merged(sorted_nodes, train, target)

            def og_size(target):
                sel = select(target)
                merged = set()
                for o in sel:
                    tid = train[o]
                    merged.update(m.GLOBAL_NEIGHBORS_DICT[tid]); merged.add(tid)
                return len(merged)

            def condense(frac):
                """the original main() loop body for one budget fraction (m = 0.9); returns the final networkx graph + stats"""
                target = float(f"{frac * size_full:.2f}")
                ogsize = og_size(target)
                upscale = 1 + 0.9 / (1 - 0.9)
                sel = select(target * upscale)
                g = nx.Graph()
                for o in sel:
                    tid = train[o]
                    nbrs = m.GLOBAL_NEIGHBORS_DICT[tid]
                    g.add_node(tid)
                    row_center = adj[[tid]]
                    for nb in nbrs:
                        g.add_node(nb)
                        ego = row_center.multiply(adj[[nb]])
                        for nn_ in ego.tocoo().col:
                            g.add_edge(*sorted((nb, nn_)))
                        g.add_edge(*sorted((tid, nb)))
                for node in g.nodes:
                    g.nodes[node]["target"] = node in train_set
                    g.nodes[node]["y"] = dd.y[node]
                pers = {node: 0 for node in g.nodes()}
                lam = 1.0 / len(sel) if len(sel) else 0.0
                for o in sel:
                    pers[train[o]] = lam
                ppr = sorted(nx.pagerank(g, personalization=pers).items(), key=lambda kv: kv[1])
                todel = len(ppr) - ogsize
                if todel < 0:
                    raise MethodConfigError(f"the {upscale:g}x budget selected fewer nodes ({len(ppr)}) than the 1x budget ({ogsize}); the "
                                            f"original `assert todel >= 0` would fail")
                for node, _ in ppr[:todel]:
                    g.remove_node(node)
                n_pre = g.number_of_nodes()
                g = m.match_distribution(g, dd, train, sorted_nodes)
                for node in g.nodes:
                    g.nodes[node]["target"] = node in train_set
                return g, {"frac": float(frac), "target_size": target, "ogsize": int(ogsize), "n_roots": len(select(target)),
                           "n_before_class_match": int(n_pre), "n_final": g.number_of_nodes()}

            trials = []
            if budget_mode == "bytes":
                graph, st = condense(ratio)
                trials.append(st)
                chosen = st
            else:
                # search the byte fraction so that the ORIGINAL algorithm returns about n_syn nodes (monotone step function of the budget)
                lo, hi = 1e-9, 1.0
                for _ in range(int(self.method_kwargs.get("max_search", 40))):
                    mid = math.sqrt(lo * hi)
                    if og_size(float(f"{mid * size_full:.2f}")) >= n_syn:
                        hi = mid
                    else:
                        lo = mid
                    if hi / lo < 1.0005:
                        break
                best, graph = None, None
                for frac in (lo, hi):
                    g, st = condense(frac)
                    trials.append(st)
                    if best is None or abs(st["n_final"] - n_syn) < abs(best["n_final"] - n_syn):
                        best, graph = st, g
                # class-proportion matching moves the final count away from the pre-pruning count: walk the budget up/down in 10 % steps
                tol = max(1, int(0.02 * n_syn))
                f_up, f_dn = hi, lo
                for _ in range(int(self.method_kwargs.get("max_walk", 8))):
                    if abs(best["n_final"] - n_syn) <= tol:
                        break
                    if best["n_final"] < n_syn:
                        f_up *= 1.1; frac = f_up
                    else:
                        f_dn /= 1.1; frac = f_dn
                    g, st = condense(frac)
                    trials.append(st)
                    if abs(st["n_final"] - n_syn) < abs(best["n_final"] - n_syn):
                        best, graph = st, g
                chosen = best
            nodes = list(graph.nodes)
            idx = {v: i for i, v in enumerate(nodes)}
            e = [(idx[a], idx[b]) for a, b in graph.edges if a != b]
            ei = torch.tensor(e + [(b, a) for a, b in e], dtype=torch.long).t().contiguous() if e else torch.empty(2, 0, dtype=torch.long)
            orig = torch.tensor(nodes, dtype=torch.long)
        seconds = time.time() - t0
        # feature space: standardised with statistics of ALL rows for the SAINT datasets (the authors' StandardScaler), raw otherwise; columns = features_used
        mode = "standard" if ds in SAINT else "none"
        finfo = fit_feature_norm(data.x.float(), mode, None)
        finfo["cols"] = torch.tensor(features_used, dtype=torch.long)
        xs = apply_feature_norm(data.x.float()[orig], finfo)
        loss_mask = train_mask[orig]
        ys = torch.where(loss_mask, data.y[orig], torch.zeros_like(data.y[orig]))
        cls_counts = torch.bincount(ys[loss_mask], minlength=data.num_classes)
        self_loops = int(sum(1 for a, b in graph.edges if a == b))
        return {"x_syn": xs, "y_syn": ys, "edge_index": ei, "orig_idx": orig, "loss_mask": loss_mask, "feat_norm": finfo, "n_syn": n_syn,
                "chosen": chosen, "trials": trials, "budget_mode": budget_mode, "size_full_units": size_full, "dtype": DTYPE.get(ds, "float"),
                "features_used": nfeats, "features_total": nfeat_orig, "feature_branch": FEATURE_BRANCH.get(ds, "binary"),
                "class_counts_selected": cls_counts.tolist(), "class_counts_distill": counts.tolist(), "n_train": ntrain,
                "k": k, "rknn_sample_frac": frac_sample, "shim_torch_sparse": shim, "self_loops_dropped": self_loops,
                "memory_guard": guard, "seconds_rank": t_rank, "seconds_distill": seconds, "author_dataset": ds in AUTHOR_DATASETS}

    def to_pyg(self, raw, data):
        out = Data(x=raw["x_syn"], y=raw["y_syn"], edge_index=raw["edge_index"], num_nodes=raw["x_syn"].size(0))
        out.loss_mask = raw["loss_mask"]                      # NC trains on the labelled nodes only (Bonsai's `target`)
        out.orig_idx = raw["orig_idx"]
        out.edge_weight_is_normalized = False
        out.edge_directed = False
        out.feat_norm = raw["feat_norm"]
        ch = raw["chosen"]
        out.bonsai_info = {"budget_mode": raw["budget_mode"], "target_size_frac": ch["frac"], "target_size_units": ch["target_size"],
                           "size_full_units": raw["size_full_units"], "dtype": raw["dtype"], "ogsize_before_pruning": ch["ogsize"],
                           "n_roots": ch["n_roots"], "n_before_class_match": ch["n_before_class_match"], "n_final": ch["n_final"],
                           "search_trials": raw["trials"], "features_used": raw["features_used"], "features_total": raw["features_total"],
                           "feature_branch": raw["feature_branch"], "labelled_nodes_in_graph": int(raw["loss_mask"].sum()),
                           "unlabelled_nodes_in_graph": int((~raw["loss_mask"]).sum()),
                           "class_counts_selected": raw["class_counts_selected"], "class_counts_distill": raw["class_counts_distill"],
                           "classes_missing": [c for c, v in enumerate(raw["class_counts_selected"]) if v == 0],
                           "k": raw["k"], "rknn_sample_frac": raw["rknn_sample_frac"], "shim_torch_sparse": raw["shim_torch_sparse"],
                           "variant": "Bonsai as released: one PPR pass (10x budget -> 1x node count), class-proportion match (paper: iterative knee pruning)",
                           "hparams_tuned": None, "memory_guard": raw["memory_guard"], "n_train": raw["n_train"], "seconds_rank": raw["seconds_rank"], "seconds_distill": raw["seconds_distill"],
                           "author_dataset": raw["author_dataset"]}
        out.native_ratio = ch["frac"]
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.bonsai_info, native_ratio=out.native_ratio)
        info.update(out.bonsai_info, native_ratio=out.native_ratio)
        return out
