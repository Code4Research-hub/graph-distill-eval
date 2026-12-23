# Provenance
GCGP, "Efficient Graph Condensation via Gaussian Process" (Wang et al.), https://github.com/WANGLin0126/GCGP,
commit d81ed42. The .py / .sh / config.txt files of gcgp/, gcgp_ogb/, gcgp_reddit/ are copied byte-for-byte in the
repository's real folder layout (the repo's bundled .pt/.pth models, datasets, outputs and csv files are left out). Not
modified. The adapter drives gcgp_ogb/ (gpr.py with the active graph filter, sgnk.py, OgbLoader.py, utils.py); gcgp/ and
gcgp_reddit/ are kept for reference and for their config.txt tuned settings (read at run time).
