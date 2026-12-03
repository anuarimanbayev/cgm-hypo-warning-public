"""Nystroem RBF map + linear SVM: ``nys_svc`` (LinearSVC; a margin, returned as
sigmoid(margin)) and ``nys_svr`` (LinearSVR on a standardised target). gamma = 1 /
n_features on standardised inputs (sklearn's "scale" rule). Extended family: untuned."""

from __future__ import annotations

from cgm.models.sklearn_base import SklearnClassifier, SklearnRegressor


class NysSVCModel(SklearnClassifier):
    name = "nys_svc"
    raw_kind = "margin"


class NysSVRModel(SklearnRegressor):
    name = "nys_svr"
