"""Name -> model class map so ``model.name`` in config.yaml selects the family."""

from __future__ import annotations

from cgm.models.base import HypoModel
from cgm.models.gbt import GBTModel
from cgm.models.hgb import HGBModel
from cgm.models.lstm import LSTMModel
from cgm.models.transformer import TransformerModel

MODELS: dict[str, type[HypoModel]] = {
    GBTModel.name: GBTModel,
    HGBModel.name: HGBModel,
    LSTMModel.name: LSTMModel,
    TransformerModel.name: TransformerModel,
}


def get_model_class(name: str) -> type[HypoModel]:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None
