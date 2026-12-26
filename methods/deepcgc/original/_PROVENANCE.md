# Provenance
DeepCGC, "DeepCGC: Unveiling the Deep Clustering Mechanism of Fast Graph Condensation" (Gao, Li, Chen, Zhao, Nguyen, Yin; IEEE TKDE 38(3), March 2026),
code https://github.com/XYGaoG/DeepCGC (no commit id was available: the files are exactly what Shashwat uploaded on 2026-12-26).
Copied unmodified: main.py, README.md, requirements.txt, script.sh (the authors' name: script.sh), scr/{dataloader,models,module,utils}.py,
config/{arxiv,citeseer,cora,flickr,reddit}.yaml (the repo ships NO yaml for ogbn-products, although the paper evaluates it). Not copied: figure.png.
The repo ships no LICENSE file. main.py is a SCRIPT (runs on import) and is kept for reference; the adapter re-states its condensation lines and
calls the original functions of scr/utils.py and scr/models.py untouched.
