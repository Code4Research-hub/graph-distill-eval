# Provenance
ClustGDD, "Simple yet Effective Graph Distillation via Clustering" (KDD 2025), https://github.com/HKBU-LAGAS/ClustGDD,
commit 60825c536f794e7a3bb0ff22ae4efc07ea2d3e3a, cloned 2026-12-29; every file here is byte-identical to the repo (png/pycache none). The repo's own paper: arXiv 2505.20807.
`train_clustgdd_transduct.py` is a script that parses arguments, loads data and calls `agent.train()` (which also trains evaluation GCNs) at import; the adapter executes only its
argparse definitions (the part before `args = parser.parse_args()`), builds the data object the agent expects, and runs `ClustGDD.pretrained_clustering`, `graph_sparse`, `graph_compress`,
`graph_refusion` of `clustgdd_agent_transduct.py` in the order of `ClustGDD.train()`, skipping `test_with_val` (evaluation). The inductive agent (`clustgdd_agent_induct.py`) imports
`KDD2025_ClustGDD.utils_clustgdd`, a package path that does not exist in the repo, so it cannot run as released; it and the induct script are kept for reference only.
