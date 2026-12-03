"""Small two-layer MLP: ``mlp`` / ``mlp_reg`` (regressor on a standardised target).
early_stopping stays off: its validation_fraction is a shuffled split (rule 1); a fixed
epoch count replaces it. Extended family: untuned."""

from __future__ import annotations

from cgm.models.sklearn_base import SklearnClassifier, SklearnRegressor


class MLPModel(SklearnClassifier):
    name = "mlp"


class MLPRegModel(SklearnRegressor):
    name = "mlp_reg"
