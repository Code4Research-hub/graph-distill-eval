"""Shared glue for the GCond coreset baselines (Random, Herding). The selection classes are the authors' (herding/original/coreset/all_methods.py, loaded
unmodified); this file builds the `data`/`args` objects they expect and the embeddings Herding needs (GCond's train_coreset.py: a 2-layer GCN trained on the
FULL graph, embeds = its log-softmax output)."""
from __future__ import annotations

import importlib.util
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from common.features import apply_feature_norm, default_mode, fit_feature_norm
from common.gnn import GNNSpec, build_gnn
from .base import MethodConfigError

ORIG = Path(__file__).parent / "herding" / "original" / "coreset" / "all_methods.py"
_mod = None


def authors_classes():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("gcond_coreset_all_methods", ORIG)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


def norm_adj_sparse(edge_index, n, device):
    """D^-1/2 (A + I) D^-1/2 as a sparse CSR tensor (A binarised, as deeprobust's GCN does for an unweighted graph)."""
    ei = torch.cat([edge_index, torch.arange(n).repeat(2, 1)], 1)
    key = torch.unique(ei[0] * n + ei[1])
    row, col = key // n, key % n
    deg = torch.bincount(row, minlength=n).float()
    w = deg[row].pow(-0.5) * deg[col].pow(-0.5)
    return torch.sparse_coo_tensor(torch.stack([row, col]), w, (n, n)).coalesce().to(device).to_sparse_csr()


def gcn_embeddings(x, edge_index, y, train_idx, val_idx, nclass, device, seed, iters=600):
    """GCond's embedding model: GCN (hidden 256, dropout .5, lr .01, wd 5e-4, 600 iterations, best validation loss) on the full graph; returns the
    eval-mode log-softmax output of every node (N x C), on CPU."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    adj = norm_adj_sparse(edge_index, x.size(0), dev)
    xd, yd = x.to(dev), y.to(dev)
    tr, va = torch.as_tensor(train_idx, device=dev), torch.as_tensor(val_idx, device=dev)
    model = build_gnn(x.size(1), nclass, GNNSpec(arch="gcn", hidden_dim=256, nlayers=2, dropout=0.5, lr=0.01, weight_decay=5e-4)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best, state = float("inf"), None
    for _ in range(iters):
        model.train(); opt.zero_grad()
        torch.nn.functional.nll_loss(model(xd, adj)[tr], yd[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = torch.nn.functional.nll_loss(model(xd, adj)[va], yd[va]).item()
        if lv < best:
            best = lv; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return model(xd, adj).cpu(), best


def propagated_embeddings(x, edge_index, hops=2):
    """Untrained option (a deviation, flagged): A_norm^hops X."""
    adj = norm_adj_sparse(edge_index, x.size(0), "cpu")
    for _ in range(hops):
        x = torch.sparse.mm(adj, x)
    return x


import contextlib


@contextlib.contextmanager
def _cuda_string_noop():
    """The authors' Base.__init__ is hard-wired to `.to('cuda')` (its subclasses pass device='cuda' regardless of the argument); on a machine without CUDA this
    keeps the label tensor on the CPU. With a GPU nothing is patched."""
    if torch.cuda.is_available():
        yield; return
    orig = torch.Tensor.to
    def to(self, *a, **k):
        if a and isinstance(a[0], str) and a[0].startswith("cuda"):
            return self
        return orig(self, *a, **k)
    torch.Tensor.to = to
    try:
        yield
    finally:
        torch.Tensor.to = orig


def select(method, data, ratio, mk, seed, device="cpu"):
    """Run the authors' Random/Herding selection. Candidates = all distillation nodes; class budget = the authors' Base.generate_labels_syn with
    reduction_rate = (n_syn + .5) / #candidates so the total is exactly n_syn."""
    n_syn = int(ratio * data.num_nodes)
    nclass = int(data.num_classes)
    cand = data.distill_mask.nonzero(as_tuple=True)[0].numpy()
    labels = data.y.numpy()
    ncand = len(cand)
    if n_syn > ncand:
        raise MethodConfigError(f"n_syn={n_syn} exceeds the {ncand} labelled distillation nodes")
    rate = (n_syn + 0.5) / ncand
    ac = authors_classes()
    ds = SimpleNamespace(feat_train=np.zeros((ncand, 1)), labels_train=labels[cand], idx_train=cand)
    with _cuda_string_noop():
        agent = getattr(ac, method)(ds, SimpleNamespace(reduction_rate=rate), device="cpu")
    ncd = agent.num_class_dict
    counts = np.bincount(labels[cand], minlength=nclass)
    over = {c: (k, int(counts[c])) for c, k in ncd.items() if k > counts[c] or k < 1}
    if over:
        raise MethodConfigError(f"class budget impossible (class: (asked, available)) {over}")
    emb_info = {}
    embeds = None
    if method == "Herding":
        mode = mk.get("embedding", "gcn")
        finfo0 = fit_feature_norm(data.x.float(), default_mode(data.name), data.distill_mask)
        xn = apply_feature_norm(data.x.float(), finfo0)
        if mode == "gcn":
            val_frac = float(mk.get("val_frac", 0.2))
            rs = np.random.RandomState(zlib.crc32(f"{data.meta.get('distill_hash')}|{val_frac}".encode()) % (2 ** 31))
            tr, va = [], []
            for c in np.unique(labels[cand]):
                m = cand[labels[cand] == c]; m = m[rs.permutation(len(m))]
                k = min(max(int(round(len(m) * val_frac)), 1), len(m) - 1) if len(m) >= 2 else 0
                va += m[:k].tolist(); tr += m[k:].tolist()
            ly = data.y.clone(); ly[~data.distill_mask] = 0                      # held-out labels never reach the GCN
            dev = "cuda:0" if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
            embeds, vl = gcn_embeddings(xn, data.edge_index, ly, np.array(tr), np.array(va), nclass, dev, seed)
            emb_info = {"embedding": "gcn", "gcn": "GCond train_coreset.py: 2-layer GCN, hidden 256, lr .01, wd 5e-4, 600 its, best val loss", "gcn_train_nodes": len(tr),
                        "gcn_val_nodes": len(va), "gcn_best_val_loss": vl}
        elif mode == "propagated":
            embeds = propagated_embeddings(xn, data.edge_index)
            emb_info = {"embedding": "propagated", "note": "DEVIATION: untrained A_norm^2 X instead of the authors' GCN output"}
        else:
            raise MethodConfigError(f"embedding must be 'gcn' or 'propagated', got {mode!r}")
    sel = agent.select(embeds)
    sel = np.asarray(sel, dtype=np.int64)
    assert len(sel) == n_syn and len(set(sel.tolist())) == n_syn, (len(sel), n_syn)
    return sel, {"n_syn": n_syn, "reduction_rate_used": rate, "class_budget": {int(c): int(k) for c, k in ncd.items()}, "n_candidates": ncand, **emb_info}


def to_pyg(sel, data):
    finfo = fit_feature_norm(data.x.float(), default_mode(data.name), data.distill_mask)
    idx = torch.as_tensor(sel, dtype=torch.long)
    x = apply_feature_norm(data.x.float(), finfo)[idx]
    ei, _ = subgraph(idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    out = Data(x=x, y=data.y[idx].clone(), edge_index=ei, num_nodes=len(idx))
    out.orig_idx = idx
    out.edge_weight_is_normalized = False
    out.edge_directed = False
    out.feat_norm = finfo
    return out
