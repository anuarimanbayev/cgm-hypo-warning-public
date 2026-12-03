"""Random forests and extra trees on native NaN support (no imputer, no scaler): at each
split, missing values go to the child learned at fit time, as for HGB and LightGBM.
Settings: config.yaml, battery.params."""

from __future__ import annotations

from cgm.models.sklearn_base import SklearnClassifier, SklearnRegressor


class RFModel(SklearnClassifier):
    name = "rf"


class RFRegModel(SklearnRegressor):
    name = "rf_reg"


class ETModel(SklearnClassifier):
    name = "et"


class ETRegModel(SklearnRegressor):
    name = "et_reg"
