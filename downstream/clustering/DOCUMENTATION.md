# Node clustering: Dink-Net (Liu et al., ICML 2023)

Original code verbatim in `original_dinknet/` (byte-identical to github.com/yueliu1999/Dink-Net, layout checked; see `_PROVENANCE.md`).
We import `pretrain/model.py` + `pretrain/utils.py` (superset of the root ones: has the k-means centre initialisation).
Code: `task.py`, `configs.py`, `metrics.py`. Entry: `evaluate.py --task clustering`.

## Protocol (label-free training, label-based scoring on held-out nodes)
1. Pre-train DinkNet with the discrimination loss only; initialise cluster centres by sklearn KMeans (n_init=20) on the embeddings.
2. Fine-tune with clustering (dilation + shrink) + 1e-10 * discrimination loss.
Distilled graph: train both stages on it, embed the REAL graph with the trained encoder, assign every real node to the nearest
learned centre (k = number of classes). Full-graph baseline (`--full`): train on the real graph itself.
Scores: ACC / NMI / ARI / macro-F1 on the held-out nodes only; modularity of the assignment on the whole real graph (label-free).
Mean +- std over `--eval-seeds` training seeds. node_mode `all` refused unless `--allow-leaky`.

## Deviations from the original scripts (all deliberate)
- Original picks the epoch with the best ACC against TRUE labels (pretrain and finetune) and starts from the shipped `models/*.pt`
  (trained on full real graphs). We use the last epoch and train from scratch on the graph being evaluated. Expect numbers slightly below the paper's
  best-epoch ones (Cora full graph, 1 seed: ACC 0.620, NMI 0.484 on held-out nodes).
- sklearn KMeans instead of libKMCUDA (no compilation). DGL not needed: `dgl`/`libKMCUDA`/`wandb`/`munkres` are stubbed at import if absent.
- The non-DGL DinkNet (1 GCN layer, spmm on a normalized adjacency, power 5) is used for EVERY dataset because it takes the already-normalized
  weighted adjacency GDEM produces. Photo/arXiv originals use DinkNet_dgl (power 10; arXiv: 3 layers, batch 8192) so those are not the exact paper setting.
- Full-batch only (no neighbour-sampling mini-batches): large graphs can OOM and are reported as OOM.
- Metrics reimplemented with scipy Hungarian (verified equal to the original Munkres `evaluation` on random data, tests/test_clustering.py).

## Hyperparameters
Original configs exist for Cora, CiteSeer, Photo (hid 512/1536/512; pretrain lr 1e-3/5e-4/1e-3, 200/200/500 epochs; finetune lr 1e-2, 200/200/100 epochs).
Others borrow (flagged `config_tuned=false`, `config_source="borrowed:<dataset>"`): pubmed->cora, computers->photo, cs/physics->citeseer,
flickr/arxiv/reddit/products->photo. Override: `--task-kwargs '{"overrides": {"pre_epochs": 50}}'`.
