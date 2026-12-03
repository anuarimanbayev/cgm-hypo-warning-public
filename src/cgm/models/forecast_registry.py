"""Name -> glucose forecast model class, selected by ``forecast.models`` in config.yaml.

Kept apart from ``registry.MODELS`` (the hypo classifiers): the two heads have different
interfaces (``predict`` in mg/dL vs ``predict_proba``) and are evaluated differently.
"""

from __future__ import annotations

from cgm.models.forecast_base import GlucoseRegressor
from cgm.models.gbt import GBTRegModel
from cgm.models.hgb import HGBRegModel
from cgm.models.persistence import PersistenceModel

FORECAST_MODELS: dict[str, type[GlucoseRegressor]] = {
    PersistenceModel.name: PersistenceModel,
    HGBRegModel.name: HGBRegModel,
    GBTRegModel.name: GBTRegModel,
}


def get_forecast_model_class(name: str) -> type[GlucoseRegressor]:
    try:
        return FORECAST_MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown forecast model {name!r}; choose from {sorted(FORECAST_MODELS)}"
        ) from None
