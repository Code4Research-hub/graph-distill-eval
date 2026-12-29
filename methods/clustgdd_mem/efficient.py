"""Memory-efficient re-statement of ClustGDD's graph_sparse -> graph_compress -> graph_refusion (the authors' file is NOT modified; these functions take the
authors' ClustGDD object as `agent` and use its args, device, consistency_loss, MLP and accuracy). SAME maths, different evaluation order:

1. attaw_ER_estimator gathers ebd[src], ebd[dst] for every edge entry (E x C floats, twice, on host): here the cosine similarities are computed in chunks of edges.
2. graph_sparse keeps one sparsified graph per class, graph_compress builds np.eye(n_syn)[labels] (dense float64 N x n_syn) and multiplies (P^T S) P densely:
   here each class graph is sparsified, compressed straight away by scatter-adding w_uv / (|C(u)| |C(v)|) into the dense n_syn x n_syn result (this IS (P^T S P)
   with P column-normalised) and then discarded.
3. graph_refusion propagates the synthetic features T times per class graph, calling compressed_graph.to_dense() inside the loop (one dense copy per step, all kept
   by autograd, retain_graph=True). The propagated targets are LINEAR in the features: target_g = M_g (f + frcoe R) with M_g = (1-alpha) sum_{t<T} (alpha G_g)^t.
   The original builds target_feat_syn_list ONCE, before the epoch loop, with R = 0 (so its VALUES stay M_g f for all epochs) while gradients still flow to R through
   the retained chain (grad_R = frcoe M_g^T grad). Here M_g is formed once (Horner), the fixed values are M_g f and a custom autograd function returns
   frcoe M_g^T grad to R: identical values and gradients, no chain. The training loop is the authors' line by line (including `best_feat_syn_refine = R.detach()`,
   which in the original shares storage with R, so it is R's last value).
Numerical differences: float summation order only (checked on Cora)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _chunks(n, size):
    for i in range(0, n, size):
        yield i, min(i + size, n)


def compress_edges(src, dst, val, cl, sizes, k, chunk, out=None):
    """dense (P^T S P) with P_ua = 1[cl(u)=a]/size_a, diagonal removed."""
    out = torch.zeros(k, k, device=val.device, dtype=torch.float32) if out is None else out
    for a, b in _chunks(src.numel(), chunk):
        cu, cv = cl[src[a:b]], cl[dst[a:b]]
        out.index_put_((cu, cv), val[a:b] / (sizes[cu] * sizes[cv]), accumulate=True)
    out.fill_diagonal_(0)
    return out


def propagation_operator(G, alpha, T):
    """M = (1-alpha) * sum_{t=0}^{T-1} (alpha G)^t  (Horner)."""
    eye = torch.eye(G.size(0), device=G.device, dtype=G.dtype)
    S = eye.clone()
    for _ in range(T - 1):
        S = eye + alpha * (G @ S)
    return (1 - alpha) * S


def sparse_and_compress(agent, cluster_labels, adj_norm, ebd, chunk=5_000_000):
    """Equivalent of graph_sparse(sp_type='attaw') + graph_compress. Returns (list of M_g, adj_syn dense)."""
    args = agent.args
    if args.sp_type != "attaw":
        raise NotImplementedError("memory-efficient variant implements the authors' default sp_type='attaw' only")
    adj = adj_norm.coalesce()
    ei, vals = adj._indices(), adj._values()
    src, dst = ei[0], ei[1]
    E, n = vals.numel(), adj.shape[0]
    dev = vals.device
    # attaw_ER_estimator, chunked
    sim = torch.empty(E, device=dev)
    for a, b in _chunks(E, chunk):
        sim[a:b] = F.cosine_similarity(ebd[src[a:b]], ebd[dst[a:b]], dim=-1)
    vals_rw = vals * sim
    del sim
    rw = torch.sparse_coo_tensor(ei, vals_rw, adj.shape)
    degree = rw @ torch.ones(n, device=dev)
    del rw
    ER_low = (vals_rw / degree[src]) + (vals_rw / degree[dst])
    del degree
    cl = cluster_labels.long().to(dev)
    k = int(cl.max().item()) + 1
    sizes = torch.bincount(cl, minlength=k).float()
    adj_syn = compress_edges(src, dst, vals, cl, sizes, k, chunk)         # P^T adj_norm P
    ebd_stmx = F.softmax(ebd, dim=-1)
    n_keep = int(E * args.sp_ratio)
    alpha, T = args.alpha, args.postprop_num
    ops = []
    for i in range(ebd_stmx.shape[-1]):
        cp = ebd_stmx[:, i]
        w = cp[src] * cp[dst] * ER_low
        _, top = torch.topk(w, n_keep)
        del w
        G = compress_edges(src[top], dst[top], vals_rw[top], cl, sizes, k, chunk)
        del top
        ops.append(propagation_operator(G, alpha, T))
        del G
    return ops, adj_syn


class _Refine(torch.autograd.Function):
    """value = the fixed targets M f (computed once, R = 0 as in the original); gradient to R = frcoe * M^T grad (as the retained chain gives)."""
    @staticmethod
    def forward(ctx, R, fixed, M, c):
        ctx.M, ctx.c = M, c
        return fixed.clone()

    @staticmethod
    def backward(ctx, grad):
        return ctx.c * (ctx.M.t() @ grad), None, None, None


def refusion(agent, target_feat, idx_train, idx_val, labels_raw, feat_syn, ops, label_syn):
    """graph_refusion of the authors, line by line, with the propagated targets replaced by the equivalent operators `ops`."""
    g = type(agent).graph_refusion.__globals__
    MLP, utils = g["MLP"], g["utils"]
    args = agent.args
    nclass = labels_raw.max() + 1
    frcoe, csttemp = args.frcoe, args.csttemp
    feat_syn_refine = nn.Parameter(torch.zeros(feat_syn.shape[0], feat_syn.shape[1]).to(agent.device))
    with torch.no_grad():
        fixed = [M @ feat_syn for M in ops]
    model = MLP(nfeat=feat_syn.shape[-1], nhid=args.hidden, dropout=args.predropout, weight_decay=args.prewd, nlayers=args.prenlayers, lr=args.prelr,
                with_relu=False, with_bn=False, nclass=nclass, device=agent.device).to(agent.device)
    optimizer_feat = torch.optim.Adam([feat_syn_refine], lr=args.postlr_feat, weight_decay=args.postwd_feat)
    optimizer_model = torch.optim.Adam(model.parameters(), lr=args.postlr_model, weight_decay=args.postwd_model)
    best_acc_val = 0.
    coe1 = args.predcoe
    for i in range(args.postep):
        pred_list = []
        optimizer_feat.zero_grad()
        optimizer_model.zero_grad()
        pred = model(target_feat)
        pred_list.append(pred)
        for M, fx in zip(ops, fixed):
            pred_list.append(model(_Refine.apply(feat_syn_refine, fx, M, frcoe)))
        if i == args.postep // 2:
            optimizer_feat = torch.optim.Adam([feat_syn_refine], lr=args.postlr_feat * 0.1, weight_decay=args.postwd_feat)
            optimizer_model = torch.optim.Adam(model.parameters(), lr=args.postlr_model * 0.1, weight_decay=args.postwd_model)
        loss_train = F.nll_loss(pred_list[0][idx_train], labels_raw[idx_train])
        for j in range(1, len(pred_list)):
            loss_train += coe1 * F.nll_loss(pred_list[j], label_syn)
        loss_cst = agent.consistency_loss(pred_list[1:], temp=csttemp)
        loss_all = args.w1 * loss_cst + args.w2 * loss_train
        loss_all.backward()
        optimizer_model.step()
        optimizer_feat.step()
        with torch.no_grad():
            model.eval()
            output = model(target_feat)
            acc_val = utils.accuracy(output[idx_val], labels_raw[idx_val])
            if acc_val > best_acc_val:
                best_acc_val = acc_val
                best_feat_syn_refine = feat_syn_refine.detach()
    return feat_syn + frcoe * best_feat_syn_refine.detach()


def estimate_gpu_bytes(n, E, k, nclass, d_feat, sp_ratio, n_graphs):
    """Order-of-magnitude peak GPU memory (bytes) per stage, by the buffers named in the code (not measured)."""
    sparse_stage = 20 * E + 4 * E + 4 * E + 3 * 4 * E + 2 * 4 * E + 16 * int(E * sp_ratio) + 8 * n * d_feat   # adj, sim/vals_rw, ER_low, class temps, topk ws, selection, features
    refusion = n_graphs * 4 * k * k + 4 * n * d_feat + n_graphs * 4 * k * (d_feat + 512) * 3 + 2 * 4 * k * k                    # operators, target_feat, per-graph activations, temps
    return {"sparse_and_compress": int(sparse_stage), "refusion": int(refusion)}
