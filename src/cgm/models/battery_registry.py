"""Name -> class maps for ``cgm battery``.

Kept apart from ``registry.MODELS`` and ``forecast_registry.FORECAST_MODELS``, which two
existing tests pin exactly (as ``forecast_registry`` was split off before). The references
(hgb, gbt, hgb_reg, persistence) are the same classes, by reference.
"""

from __future__ import annotations

from cgm.models.base import HypoModel
from cgm.models.forecast_base import GlucoseRegressor
from cgm.models.forest import ETModel, ETRegModel, RFModel, RFRegModel
from cgm.models.gbt import GBTModel
from cgm.models.hgb import HGBModel, HGBRegModel
from cgm.models.kernel import NysSVCModel, NysSVRModel
from cgm.models.linear import LogisticModel, RidgeModel
from cgm.models.mlp import MLPModel, MLPRegModel
from cgm.models.persistence import PersistenceModel
from cgm.models.quantile import QuantileHGBRegModel

BATTERY_CLASSIFIERS: dict[str, type[HypoModel]] = {
    cls.name: cls
    for cls in (HGBModel, GBTModel, LogisticModel, RFModel, ETModel, MLPModel, NysSVCModel)
}
BATTERY_REGRESSORS: dict[str, type[GlucoseRegressor]] = {
    cls.name: cls
    for cls in (
        PersistenceModel,
        HGBRegModel,
        RidgeModel,
        RFRegModel,
        QuantileHGBRegModel,
        ETRegModel,
        MLPRegModel,
        NysSVRModel,
    )
}


def get_battery_classifier(name: str) -> type[HypoModel]:
    try:
        return BATTERY_CLASSIFIERS[name]
    except KeyError:
        raise ValueError(f"unknown battery classifier {name!r}") from None


def get_battery_regressor(name: str) -> type[GlucoseRegressor]:
    try:
        return BATTERY_REGRESSORS[name]
    except KeyError:
        raise ValueError(f"unknown battery regressor {name!r}") from None
