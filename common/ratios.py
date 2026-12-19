"""One common NUMERIC ratio grid used for cross-method comparison (not decided yet).

Every method keeps its OWN definition of what the number means (see each method's
ratios.py / DOCUMENTATION.md); this list only fixes which numbers are run, e.g.
    COMMON_RATIOS = [0.01, 0.05, 0.1]
Use:  python distill.py --dataset cora --method gdem --common-ratios
Per-method native ratios stay available via --all-ratios.
"""
COMMON_RATIOS: list = []   # TODO(user): fill in once decided
