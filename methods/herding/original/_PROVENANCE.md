# Provenance
`coreset/` (all_methods.py: Base, KCenter, Herding, Random) and `train_coreset.py` = ChandlerBang/GCond @ e0065cf (cloned 2026-12-29), byte-identical.
This is the coreset baseline code of GCond (Jin et al., ICLR 2022); the Bonsai repo (idea-iitd/Bonsai @ 85ff7f7) has no Random/Herding baseline code
(only a random-subset helper for MAG240M). GraphSlim (Emory-Melody) re-ships the same Herding/Random selection loops (verified identical logic).
`train_coreset.py` is not executed (it needs deeprobust, CUDA and the authors' splits); it documents the embeddings: a 2-layer GCN (hidden 256, lr .01, wd 5e-4,
600 iterations, validation-selected) trained on the FULL graph with the train labels, `embeds = model.predict()` (log-softmax outputs, N x C).
