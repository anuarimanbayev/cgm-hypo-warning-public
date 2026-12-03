from __future__ import annotations

import pytest

from cgm.models.base import HypoModel
from cgm.models.registry import MODELS, get_model_class


def test_registered_families() -> None:
    # gbt (LightGBM) and hgb (sklearn) are compared on identical splits; see CLAUDE.md
    assert set(MODELS) == {"gbt", "hgb", "lstm", "transformer"}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_implements_interface(name: str) -> None:
    cls = get_model_class(name)
    assert issubclass(cls, HypoModel)
    for method in ("fit", "predict_proba", "save", "load"):
        assert callable(getattr(cls, method))


def test_unknown_model_name_is_clear() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        get_model_class("xgboost")
