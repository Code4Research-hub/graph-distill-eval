"""One common NUMERIC ratio grid used for cross-method comparison (not decided yet).

Project definition: ratio = synthetic nodes / ALL nodes of the real graph, n_syn = int(ratio*N).
A method's own native ratio is recorded in its output metadata. This list fixes which numbers are run, e.g.
    COMMON_RATIOS = [0.01, 0.05, 0.1]
Use:  python distill.py --dataset cora --method gdem --common-ratios
Per-method native ratios stay available via --all-ratios.
"""
COMMON_RATIOS: list = []   # TODO(user): fill in once decided
