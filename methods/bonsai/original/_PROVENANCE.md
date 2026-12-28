# Provenance
Bonsai, "Bonsai: Gradient-free Graph Condensation for Node Classification" (Gupta, Jain, Ramani, Kodamana, Ranu; ICLR 2025),
https://github.com/idea-iitd/Bonsai, commit 85ff7f7622999cc384fe52721065fa348438feb0 (2025-03-21), cloned 2026-12-28; the copied files are byte-identical.
Copied: main.py, utils.py, WL_Distance2.py, model.py, load_saint_dataset.py, my_profiling.py, timing.py, README.md, requirements.txt, run.sh,
saved_ours/{model.py,train_all.sh,train_bonsai.py}. Not copied: baselines/ (the authors' scripts for other methods), mag240m/, datasets/ (empty).
The repo ships no LICENSE file. main() in main.py is one function that parses arguments, loads data and trains a GCN; the adapter re-states its
condensation lines (same order) and calls the ORIGINAL functions of main.py and utils.py / WL_Distance2.py (size, build_neighborhood_dict_sparse,
compute_wl_representations, transform_features_with_tree, repr_to_dist, dist2rknn_sorting, rknn_sorted2budget_select_merged, match_distribution).
