"""ClustGDD, memory-efficient variant (`--method clustgdd_mem`): the SAME algorithm, hyper-parameters, budget, validation carve-out and output as `clustgdd`, with graph_sparse /
graph_compress / graph_refusion evaluated in a different order so that ogbn-arxiv 3% and Reddit fit in memory (see efficient.py for the exact correspondence). The authors'
files stay untouched; this is an EXTRA row, not a replacement for `clustgdd` (which reports the authors' code as it is, OOM included)."""
from __future__ import annotations

from ..clustgdd import adapter as base
from ..clustgdd.adapter import Distiller as _Orig
from . import efficient as E


class Distiller(_Orig):
    name = "clustgdd_mem"
    ratio_definition = _Orig.ratio_definition + " (memory-efficient evaluation order, same maths; see methods/clustgdd_mem/efficient.py)"

    def _guard_allocs(self, n, n_syn, E_, nclass, sp_type):
        # no dense N x n_syn matrix and no E x C host gather any more; the largest host object left is the edge list itself (handled by the real run)
        return {"edge_list_int64_pairs": 16 * E_}

    def _condense(self, agent, args, gdata):
        import time
        feat_syn, labels_syn, cluster_labels, adj_norm, features, adj, labels, target_feat, idx_tr, idx_va, ebd = agent.pretrained_clustering(gdata)
        t_pc = time.time()
        n, Ecount = adj_norm.shape[0], int(adj_norm._nnz())
        k, C, d = int(feat_syn.size(0)), int(ebd.size(1)), int(feat_syn.size(1))
        self.last_estimate = E.estimate_gpu_bytes(n, Ecount, k, C, d, args.sp_ratio, C)
        ops, adj_syn = E.sparse_and_compress(agent, cluster_labels, adj_norm, ebd)
        del adj_norm, adj, features, ebd
        feat_syn = E.refusion(agent, target_feat, idx_tr, idx_va, labels, feat_syn, ops, labels_syn)
        return feat_syn, labels_syn, cluster_labels, adj_syn, t_pc

    def to_pyg(self, raw, data):
        out = super().to_pyg(raw, data)
        out.clustgdd_info["variant"] = "ClustGDD transductive agent, attaw sparsification, no evaluation GNN; MEMORY-EFFICIENT evaluation order (clustgdd_mem)"
        out.clustgdd_info["gpu_estimate_bytes"] = getattr(self, "last_estimate", None)
        return out
