"""Clustering scores. ACC/F1 use Hungarian matching of predicted clusters to classes (scipy, equivalent to the
original utils.evaluation's Munkres), NMI uses the arithmetic average like the original. Modularity is label-free."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score


def cluster_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    _, t = np.unique(y_true, return_inverse=True)
    pu, p = np.unique(y_pred, return_inverse=True)
    cont = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(cont, (t, p), 1)
    r, c = linear_sum_assignment(-cont)            # maximise matched nodes; extra clusters stay unmatched
    mapping = {int(ci): int(ri) for ri, ci in zip(r, c)}
    mapped = np.array([mapping.get(int(x), -1) for x in p])
    return {"acc": float((mapped == t).mean()),
            "nmi": float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")),
            "ari": float(adjusted_rand_score(y_true, y_pred)),
            "f1": float(f1_score(t, mapped, average="macro", labels=list(range(t.max() + 1))))}


def modularity(edge_index: torch.Tensor, labels: torch.Tensor, num_nodes: int) -> float:
    """Newman modularity of a node partition on an undirected graph given with both edge directions.
    Q = sum_c [ intra_c / E - (deg_c / E)^2 ], E = number of directed edge entries (= 2m)."""
    E = edge_index.size(1)
    if E == 0:
        return 0.0
    lab = labels.long()
    src, dst = edge_index
    k = int(lab.max()) + 1
    intra = torch.bincount(lab[src][lab[src] == lab[dst]], minlength=k).double()
    deg = torch.bincount(lab[src], minlength=k).double()
    return float((intra / E - (deg / E) ** 2).sum())
