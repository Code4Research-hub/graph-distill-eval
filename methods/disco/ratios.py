"""DisCo's own reduction rate, the authors' per-dataset settings and the project's ratio definition."""

RATIO_DEFINITION = (
    "PROJECT definition (all methods): ratio r = synthetic nodes / ALL N nodes, n_syn = int(r * N). DisCo's own `--reduction_rate` is a fraction of the "
    "LABELLED training nodes of EACH class: the original generate_labels_syn gives class c ceil(count_c * rate) synthetic nodes (so the total can "
    "exceed rate * #labelled by up to C - 1). The authors' rates: Cora 0.25/0.5/1.0 x the 140 public labels (final 1.3/2.6/5.2 % of all nodes), "
    "ogbn-arxiv 0.001/0.005/0.01 (90,941 train nodes), ogbn-products 0.005/0.01/0.1 (baseline_comparison.sh; the paper text says 0.25/0.5/1 % of the "
    "label rate), Reddit/Reddit2 0.0005/0.001/0.002 (inductive script). The adapter keeps the original per-class ceil allocation and chooses the "
    "rate so that the total is as close as possible to n_syn (size_mode='match', default; 'rate' uses n_syn/#labelled directly); requested vs achieved "
    "is recorded."
)
RATIOS = {"cora": [0.25, 0.5, 1.0], "ogbn-arxiv": [0.001, 0.005, 0.01], "ogbn-products": [0.005, 0.01, 0.1], "reddit": [0.0005, 0.001, 0.002]}

# Settings of the authors' released scripts (baseline_comparison.sh passes only --dataset --edge_pred aggr --condensing_loop --reduction_rate --gpu_id --model --seed)
AUTHOR_LOOP = {"cora": 1500, "ogbn-arxiv": 1500, "ogbn-products": 2500, "reddit": 2500}      # condensing_loop; others borrowed: 1500 (script default)
BORROWED_LOOP = 1500
# edge threshold: the transductive script's default is 1.00 (used by every transductive row of baseline_comparison.sh), the inductive (Reddit) one 0.99,
# the papers100M one 0.9999; the paper's guidance is {0.9, 0.95, 0.99} and its Table 9 compares 0.95 / 0.99 (ogbn-arxiv, 0.5 %).
# PROJECT default (coordinator's pick 2026-12-29, not the authors' transductive default): 0.99 for every dataset. It is in the paper's recommended set, equals
# the authors' own default for Reddit, and 1.00 leaves the graphs almost edgeless. Departs from the transductive script's 1.00; `threshold=1.0` restores it.
AUTHOR_THRESHOLD = {"reddit": 0.99}              # the authors' script defaults that differ from ours: none (kept for the record)
SCRIPT_DEFAULT_THRESHOLD = 1.00
DEFAULT_THRESHOLD = 0.99
# link-prediction pre-training epochs are HARD-CODED in the transductive script's link_prediction(): arxiv 10000, products 20000, everything else 500
# (the inductive script uses 10000 for Reddit/Reddit2 and 30000 otherwise; those cannot be selected without editing the original)
def edge_predictor_epochs(dataset):
    return 10000 if dataset == "ogbn-arxiv" else 20000 if dataset == "ogbn-products" else 500
AUTHOR_DATASETS = {"cora", "ogbn-arxiv", "ogbn-products", "reddit"}
# the authors' get_dataset: PyG NormalizeFeatures for all, plus a StandardScaler fit on the TRAIN rows for ogbn-arxiv and reddit2
def feature_mode(dataset):
    return "row_standard" if dataset == "ogbn-arxiv" else "row"
