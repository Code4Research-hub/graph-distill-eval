"""Dataset loading for all seven benchmark graphs used in the paper."""

import torch
from torch_geometric import datasets as pyg_datasets
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_undirected


def load_dataset(name, device, root="./data"):
    """Load one of the seven benchmark datasets.

    Args:
        name: one of {'cora', 'citeseer', 'pubmed', 'photo', 'computers', 'cs', 'physics'}
        device: torch.device to move the graph to
        root: directory to download/cache raw data into

    Returns:
        A PyG Data object with `.num_classes` set, moved to `device`.
    """
    name = name.lower()
    loaders = {
        "cora":      lambda: pyg_datasets.Planetoid(root, "Cora", transform=NormalizeFeatures()),
        "citeseer":  lambda: pyg_datasets.Planetoid(root, "CiteSeer", transform=NormalizeFeatures()),
        "pubmed":    lambda: pyg_datasets.Planetoid(root, "PubMed", transform=NormalizeFeatures()),
        "photo":     lambda: pyg_datasets.Amazon(root, "Photo", transform=NormalizeFeatures()),
        "computers": lambda: pyg_datasets.Amazon(root, "Computers", transform=NormalizeFeatures()),
        "cs":        lambda: pyg_datasets.Coauthor(root, "CS", transform=NormalizeFeatures()),
        "physics":   lambda: pyg_datasets.Coauthor(root, "Physics", transform=NormalizeFeatures()),
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(loaders)}.")

    dataset = loaders[name]()
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    data.num_classes = dataset.num_classes
    return data.to(device)
