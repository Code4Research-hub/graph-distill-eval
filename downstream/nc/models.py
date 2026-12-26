"""GCN / GAT / GIN node classifiers, taken from Bonsai's model.py (the PyG ones only; the
torch_sparse GraphConvolution/GCN_inductive variants are not needed). Original copy: original_bonsai/model.py.

Changes vs Bonsai: forward(x, edge_index, edge_weight=None, normalized=False).
 * edge_weight is used by GCN only (GATConv/GINConv have no scalar edge weight; it is ignored there).
 * normalized=True means edge_weight is ALREADY a normalized adjacency (e.g. GDEM's I - U L U^T): GCNConv's own
   symmetric normalization and self loops are switched off, exactly like GDEM's original evaluation, which feeds
   the synthetic adjacency to the GCN as is. The real graph is always propagated with normalized=False.
"""
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn

SAINT = {"flickr", "ogbn-arxiv", "reddit"}


def default_hidden(dataset: str) -> int:        # Bonsai: 1024 for GraphSAINT datasets, else 128
    return 1024 if dataset in SAINT else 128


class GCN(nn.Module):
    def __init__(self, indim, outdim, *, hidim=128):
        super().__init__()
        self.l1 = gnn.GCNConv(indim, hidim)
        self.l2 = gnn.GCNConv(hidim, outdim)

    def forward(self, x, edge_index, edge_weight=None, normalized=False):
        for conv in (self.l1, self.l2):
            conv.normalize = not normalized         # read at call time by GCNConv.forward
        h = F.relu(self.l1(x, edge_index, edge_weight))
        return self.l2(h, edge_index, edge_weight)

    def forward_real(self, x, ops):                 # memory-light inference on the real graph (common/lightgnn.py)
        return ops.gcn(self.l2, F.relu(ops.gcn(self.l1, x, base=True)))


class GAT(nn.Module):
    def __init__(self, indim, outdim, *, hidim=128):
        super().__init__()
        self.l1 = gnn.GATConv(indim, hidim)
        self.l2 = gnn.GATConv(hidim, outdim)

    def forward(self, x, edge_index, edge_weight=None, normalized=False):
        return self.l2(F.relu(self.l1(x, edge_index)), edge_index)

    def forward_real(self, x, ops):
        return ops.gat(self.l2, F.relu(ops.gat(self.l1, x)))


class GIN(nn.Module):
    def __init__(self, indim, outdim, *, hidim=128):
        super().__init__()
        self.l1 = gnn.GINConv(nn.Linear(indim, hidim))
        self.l2 = gnn.GINConv(nn.Linear(hidim, outdim))

    def forward(self, x, edge_index, edge_weight=None, normalized=False):
        return self.l2(F.relu(self.l1(x, edge_index)), edge_index)

    def forward_real(self, x, ops):
        return ops.gin(self.l2, F.relu(ops.gin(self.l1, x, base=True)))


MODELS = {"GCN": GCN, "GAT": GAT, "GIN": GIN}
