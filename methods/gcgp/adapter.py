"""GCGP (Wang et al., "Efficient Graph Condensation via Gaussian Process") adapter.

Original code lives UNTOUCHED in ./original (repo layout gcgp/, gcgp_ogb/, gcgp_reddit/). We drive gcgp_ogb/ for EVERY dataset:
its gpr.py applies the graph filter G_s <- GCF(A_s, G_s, K) (the paper's method; the line is commented out in gcgp/gpr.py, where
the SGNK kernel then ignores A_s and Alpha receives NO gradient), plus sgnk.py (kernel), OgbLoader.py (target-side feature
propagation and batching) and utils.py. Only the structure-learning variant (learn_A=1) is run: structure-free is out of scope.

What the adapter re-states (glue; these are SCRIPT bodies in the original, not importable):
  * main.py's training loop (init x_s,y_s ~ U[0,1], Alpha ~ 2U[0,1], A_s = I, Adam on x_s,y_s and Alpha, MSE(softmax(K_ts b), onehot),
    gradient accumulation, last-epoch result). Test-set evaluation per epoch is dropped (it uses held-out labels).
  * OgbNodeDataLoader.__init__ for the ogb branch: standardise features over all nodes, propagate K hops over the real graph, take the
    DISTILLATION nodes (data.distill_mask) as the target set. The original object is used (normalize_data, GCF, sub_A, train_loader),
    only its dataset reading is replaced by our PyG Data.
Differences on purpose:
  * adjacency saved from Alpha via the method's OWN discretize(train=False) at the LAST epoch (ogb main.py saves sigmoid(identity)
    and so never saves learned edges; gcgp/main.py saves from Alpha). The matrix is directed; it is kept directed (as the authors'
    link-prediction script uses it) with the orientation of the method's own propagation (message j->i for A[i,j]=1; the authors'
    downstream scripts use the transpose, available as method_kwargs orientation=authors_script); symmetrize=true gives the OR graph. Density before/after OR recorded.
  * the original eval path of discretize computes Alpha/(1+Alpha) without clamping Alpha at 0 (the training path clamps), so an entry
    with Alpha < -1 becomes an edge; kept as is and counted (`alpha_entries_below_minus1`).
  * A_t (target-side sparse adjacency) is not built: the SGNK kernel ignores both adjacency arguments.
  * soft labels: y_s are regression targets (unnormalised). hard y = argmax; y_soft = clamp(y_s, 0) row-normalised (uniform-free
    fallback: one-hot of the argmax when a row is all <= 0). Raw y_s is kept as `y_raw`.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data

from ..base import BaseDistiller, MethodConfigError
from .._isolate import isolated_import
from . import utils as U
from .ratios import PUBLIC_TRAIN_SIZE, RATIOS, RATIO_DEFINITION

HERE = Path(__file__).parent
ORIG = HERE / "original"
OGB = ORIG / "gcgp_ogb"
STUBS = ["ogb", "ogb.nodeproppred"]            # OgbLoader imports `dataset` from ogb at module level; never used here


def setup_seed(seed):                           # = main.py setup_seed
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def feature_stats(x: torch.Tensor):
    """mean / scale of OgbNodeDataLoader.normalize_data (population over ALL nodes, unbiased std, zero std -> 1)"""
    mean, std = x.mean(dim=0), x.std(dim=0)
    std = std.clone()
    std[std == 0] = 1
    return mean, std


def make_loader(m, data, hp, dev):
    """OgbNodeDataLoader built from our Data, mirroring the ogb branch of its __init__ line by line (original methods used)."""
    L = m.OgbLoader.OgbNodeDataLoader.__new__(m.OgbLoader.OgbNodeDataLoader)
    nn.Module.__init__(L)
    n, dim = data.x.shape
    L.n, L.dim, L.device = n, dim, dev
    ei = data.edge_index
    Adj = torch.sparse_coo_tensor(ei, torch.ones(ei.shape[1]), torch.Size([n, n]))
    eye = torch.sparse_coo_tensor(torch.arange(n).repeat(2, 1), torch.ones(n), (n, n))
    L.Adj, L.edge_index = (Adj + eye).to(dev), ei.to(dev)
    L.features = L.GCF(L.Adj, L.normalize_data(data.x.float()), k=hp["K"]).to(dev)
    L.labels = data.y.to(dev)
    L.train_idx = data.distill_mask.nonzero(as_tuple=True)[0].to(dev)
    L.test_idx = data.heldout_mask.nonzero(as_tuple=True)[0].to(dev)      # never read by train_loader
    L.n_train, L.n_test = len(L.train_idx), len(L.test_idx)
    L.train_batch_size = hp["batch"]
    L.n_classes = data.num_classes
    L.train_feat, L.train_label = L.features[L.train_idx], L.labels[L.train_idx]
    L.train_Adj = L.sub_A(L.Adj, L.train_idx)
    L.train_batch = torch.ceil(torch.tensor(L.n_train / hp["batch"])).to(torch.int)
    L.num_hops = hp["num_hops"]
    return L


class Distiller(BaseDistiller):
    name = "gcgp"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive: labels of data.distill_mask nodes only (node_mode all|split|heldout)"
    uses_gnn = False
    gnn_policy = "n/a"       # kernel regression; the only graph operator is the fixed GCF filter, no GNN is trained

    # method_kwargs: hparams={ridge,K,norm,epochs,lr_X,L,batch,accumulate,num_hops} (overrides), diag=true
    def check_ratio(self, dataset, ratio):
        if not (0 < ratio < 1.0):
            raise MethodConfigError(f"ratio is a fraction of all nodes, must be in (0,1), got {ratio}")

    def distill_raw(self, data, ratio, seed):
        n_syn = int(ratio * data.num_nodes)
        hp, src = U.resolve_hparams(data.name, n_syn, ORIG, self.method_kwargs.get("hparams"))
        dev = torch.device(self.device)
        t0 = time.time()
        with isolated_import(OGB, ["gpr", "sgnk", "OgbLoader", "utils"], stubs=STUBS) as m:
            setup_seed(seed)
            loader = make_loader(m, data, hp, dev)
            TRAIN_K = int(loader.train_batch)
            n_class, dim = data.num_classes, data.x.size(1)
            kernel = m.sgnk.SimplifyingGraphNeuralKernel(L=hp["L"]).to(dev)
            GPR = m.gpr.GaussianProcessRegression(kernel.nodes_gram, torch.tensor(hp["ridge"]).to(dev), K=hp["K"]).to(dev)
            mse = nn.MSELoss().to(dev)
            x_s = torch.rand(n_syn, dim).to(dev)
            y_s = torch.rand(n_syn, n_class).to(dev)
            A_s = torch.eye(n_syn).to(dev)
            x_s.requires_grad = True
            y_s.requires_grad = True
            Alpha = (torch.rand(n_syn, n_syn).to(dev)) * 2
            Alpha.requires_grad = True
            alpha0 = Alpha.detach().clone()
            opt_X = torch.optim.Adam([x_s, y_s], lr=hp["lr_X"])
            opt_A = torch.optim.Adam([Alpha], lr=hp["lr_X"])         # main.py: lr_A = lr_X when learn_A
            acc_steps, grad_first, losses = hp["accumulate"], None, []
            for epoch in range(hp["epochs"]):
                ep_loss = []
                for i, b in enumerate(loader.train_loader()):
                    xt = b.x.to(dev)
                    yt = F.one_hot(b.y.reshape(-1), n_class).to(dev)
                    pred, _ = GPR.forward(xt, x_s, yt, y_s, None, A_s, Alpha, epoch, train=1, learnA=1, norm=hp["norm"])
                    loss = mse(pred.to(torch.float32), yt.to(torch.float32)) / acc_steps
                    loss.backward()
                    if (i + 1) % acc_steps == 0 or i == TRAIN_K - 1:
                        if grad_first is None:
                            grad_first = float(Alpha.grad.abs().sum()) if Alpha.grad is not None else 0.0
                        opt_A.step(); opt_A.zero_grad()
                        opt_X.step(); opt_X.zero_grad()
                    ep_loss.append(loss.item() * acc_steps)
                losses.append(float(np.mean(ep_loss)))
            # last epoch, the method's own discretisation of Alpha (eval path of gpr.discretize)
            with torch.no_grad():
                A_bin = GPR.discretize(Alpha.detach(), train=False).cpu()
        mean, std = feature_stats(data.x.float())
        return {"x_syn": x_s.detach().cpu(), "y_raw": y_s.detach().cpu(), "A_bin": A_bin, "Alpha": Alpha.detach().cpu(),
                "alpha_init_density": float((alpha0 / (1 + alpha0) > 0.5).float().mean()),
                "alpha_flip_frac": float(((alpha0 / (1 + alpha0) > 0.5) != (Alpha.detach() / (1 + Alpha.detach()) > 0.5)).float().mean()),
                "alpha_negative": int((Alpha.detach() < 0).sum()), "alpha_below_minus1": int((Alpha.detach() < -1).sum()), "alpha_grad_first_step": grad_first,
                "loss_first": losses[0], "loss_last": losses[-1], "hparams": hp, "hp_source": src, "n_syn": n_syn,
                "feat_stats": (mean, std), "seconds_distill": time.time() - t0,
                "native_ratio": float(n_syn),     # GCGP's native size is an absolute node count (cond_size)
                "native_equiv_train_ratio": (n_syn / PUBLIC_TRAIN_SIZE[data.name] if data.name in PUBLIC_TRAIN_SIZE else None)}

    def to_pyg(self, raw, data):
        ei, stats = U.adjacency_to_graph(raw["A_bin"], bool(self.method_kwargs.get("symmetrize", False)),
                                      self.method_kwargs.get("orientation", "method"))
        ys = raw["y_raw"]
        pos = ys.clamp(min=0)
        soft = pos / pos.sum(1, keepdim=True).clamp(min=1e-12)
        dead = pos.sum(1) <= 0
        if dead.any():
            soft[dead] = F.one_hot(ys[dead].argmax(1), ys.size(1)).float()
        n = ys.size(0)
        out = Data(x=raw["x_syn"], y=ys.argmax(1), edge_index=ei, num_nodes=n)
        out.y_soft, out.y_raw = soft, ys
        out.edge_weight_is_normalized = False
        out.edge_directed = not bool(self.method_kwargs.get("symmetrize", False))
        mean, std = raw["feat_stats"]
        # gpr.forward matches GCF(A_s, X_s, K) against GCF(A, X, K) of the real features: the saved X_s is the UN-propagated input
        # (a GNN on (X_s, A_s) mirrors a GNN on (X, A)). So the matching evaluation transform is standardisation only (gcf_hops=0,
        # default). eval_gcf_hops=K (method_kwargs) propagates the real features K times first, as the authors' small-dataset
        # generalization.py does for the gcgp/ variant whose filter is commented out; kept as an option and recorded.
        eval_hops = int(self.method_kwargs.get("eval_gcf_hops", 0))
        out.feat_norm = {"mode": "standard", "mean": mean, "scale": std, "gcf_hops": eval_hops}
        out.method_hparams = raw["hparams"]
        out.gcgp_info = {"hparams": raw["hparams"], "hparams_tuned": raw["hp_source"]["tuned"], "hparams_source": raw["hp_source"],
                         "graph": stats, "alpha_init_density": raw["alpha_init_density"], "alpha_flip_frac": raw["alpha_flip_frac"],
                         "alpha_negative_entries": raw["alpha_negative"], "alpha_entries_below_minus1": raw["alpha_below_minus1"], "alpha_grad_first_step": raw["alpha_grad_first_step"],
                         "loss_first": raw["loss_first"], "loss_last": raw["loss_last"],
                         "soft_label_rule": "clamp(y_s,0) row-normalised; one-hot argmax if row <= 0",
                         "variant": "gcgp_ogb/gpr.py (graph filter active), SGNK, learn_A=1, last epoch",
                         "seconds_distill": raw["seconds_distill"]}
        out.native_ratio = raw["native_ratio"]
        return out

    def finalize(self, out, data, info):
        out = super().finalize(out, data, info)
        out.meta.update(out.gcgp_info, native_ratio=out.native_ratio)
        info.update(out.gcgp_info, native_ratio=out.native_ratio)
        return out
