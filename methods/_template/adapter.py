"""Copy this folder to methods/<method_name>/, drop the original code into ./original/,
and fill in the three TODOs. Never edit the original code."""
from ..base import BaseDistiller
from .ratios import RATIO_DEFINITION, RATIOS


class Distiller(BaseDistiller):
    name = "template"
    ratio_definition = RATIO_DEFINITION
    ratios = RATIOS
    setting = "transductive"

    def check_ratio(self, dataset, ratio):
        super().check_ratio(dataset, ratio)       # TODO method-specific validity range

    def distill_raw(self, data, ratio, seed):
        # TODO: convert `data` (PyG) -> original input format, call original entry point,
        # return its raw output.
        raise NotImplementedError

    def to_pyg(self, raw, data):
        # TODO: raw output -> torch_geometric.data.Data(x=..., edge_index=..., y=...)
        raise NotImplementedError
