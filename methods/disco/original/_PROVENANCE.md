# Provenance
DisCo, "Disentangled Condensation for Large-scale Graphs" (Xiao, Wang, Liu; WWW 2025), https://github.com/BangHonor/DisCo,
commit 926429cb9a5bb39c1a2d8ef7b643ab3e483bd9f7, cloned 2026-12-29. Everything here is byte-identical to the repo (and to the user's uploads of 2026-12-29),
except that the png figure and compiled caches are not copied. models/convs_large/ is the authors' folder name (the uploads came flat).
The scripts (LargeScaleCondensing*.py) run argparse, CUDA setup, data loading, condensation AND training of the evaluation GNN at import/in
`__main__`; the adapter executes the part before `if __name__ == '__main__':` (argparse, imports, function definitions) and re-states the `__main__`
setup lines (same order) before calling the ORIGINAL functions generate_labels_syn, get_ini_feat, get_kcenter_feat, link_prediction,
node_condensation, edge_construction of the transductive script. train_on_syn_graph (evaluation) is not called. The inductive and sampled scripts,
train_original*.py, nas_*.py, train_coreset_papers100M.py and utils_graphsaint.py are kept for reference only.
