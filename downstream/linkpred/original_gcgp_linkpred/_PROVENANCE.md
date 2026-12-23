# Provenance
link_pred/{link_pred.py, link_pred_GCGP.py, link_pred_GCond.py, test.py} of https://github.com/WANGLin0126/GCGP (commit d81ed42),
byte-for-byte; the bundled .pt/.pth files and datasets are left out. Reference only, never imported: these are scripts that run
on import. The protocol that is reused (2-layer GCN 128->64, dot-product decoder, BCE with sampled negatives re-drawn every
epoch, 300 epochs, validation AUC every 20 epochs, best-validation model, 5 % val / 10 % test edges) and the places where ours
differs on purpose are listed in ../DOCUMENTATION.md.
