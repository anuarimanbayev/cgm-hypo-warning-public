"""Linear families: ``logistic`` (LogisticRegression, L2, lbfgs) and ``ridge`` (a linear ARX
forecaster). Both get median imputation with indicators and standardisation, fitted on the
fit rows only (``sklearn_base.impute_and_scale``). Settings: config.yaml, battery.params."""

from __future__ import annotations

from cgm.models.sklearn_base import SklearnClassifier, SklearnRegressor


class LogisticModel(SklearnClassifier):
    name = "logistic"


class RidgeModel(SklearnRegressor):
    name = "ridge"
