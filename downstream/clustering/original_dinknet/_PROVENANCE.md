Verbatim copy (byte-identical, checked) of github.com/yueliu1999/Dink-Net at the commit cloned 2026-12-20:
main.py model.py utils.py requirements.txt README.md scripts/*.sh pretrain/{model,utils,pretrain}.py pretrain/README.md.
Not copied: data/datasets.zip, models/models.zip (pretrained on the full real graphs: would leak), pretrain/libKMCUDA.so, paper.pdf, assets/.
We import pretrain/model.py + pretrain/utils.py (superset of the root versions: adds the k-means centre initialisation).
