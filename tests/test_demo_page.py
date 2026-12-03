"""``cgm demo-page`` (v2.0/public-demo plan, Part B tests 1-5 and 7), on synthetic folds.

Written before ``cgm.demo.build``. The guards are the existing ones
(``app_runs.check_public``, ``provenance.check_ids``); no second guard is written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.app_runs import NotPublicError
from cgm.data.provenance import DatasetMismatchError
from cgm.demo import build
from tests import demo_fixture as fx

OPEN_JSON = Path(__file__).resolve().parents[1] / "docs" / "public" / "open_headline.json"


def _settings(tmp_path: Path, **kw) -> build.DemoSettings:
    base = {
        "dataset": "sim_t2dm",
        "runs": {60: tmp_path / "demo_gbt", 30: tmp_path / "demo_gbt_h30"},
        "forecast_model": "gbt_reg",
        "forecast_run": 60,
        "out_dir": tmp_path / "out",
        "headline_json": OPEN_JSON,
    }
    return build.DemoSettings(**(base | kw))


def _folds(tmp_path: Path, **kw) -> dict[int, pd.DataFrame]:
    p60 = fx.predictions(seed=0)
    p30 = fx.predictions(seed=0).assign(p_cal=fx.predictions(seed=1)["p_cal"])
    p30 = p30.drop(index=p30.index[-3:])  # a 30-min label unknown at the end: no row
    fx.make_fold(tmp_path / "demo_gbt", 60, preds=p60, threshold=0.3, **kw)
    fx.make_fold(tmp_path / "demo_gbt_h30", 30, preds=p30, threshold=0.25, **kw)
    return {60: p60, 30: p30}


def _forecast(preds: pd.DataFrame):
    frame = fx.forecast_frame(preds)

    def fn(fold_dir: Path, model: str, horizons: list[int]) -> pd.DataFrame:
        assert model == "gbt_reg" and sorted(horizons) == [30, 60]
        return frame

    return fn, frame


def _build(tmp_path: Path, out: Path | None = None, **kw) -> tuple[Path, dict, pd.DataFrame]:
    preds = _folds(tmp_path) if not (tmp_path / "demo_gbt").exists() else None
    preds = preds or {60: fx.predictions(seed=0)}
    fn, frame = _forecast(preds[60])
    settings = _settings(tmp_path, out_dir=out or tmp_path / "out", **kw)
    page = build.build(settings, fx.gate(), forecast_fn=fn)
    return page, build.extract_payload(page.read_text()), frame


# 1. refuses a run whose recorded dataset is not public (the reused app guard)
@pytest.mark.parametrize("dataset", [{}, {"name": "bristol_t1d"}])
def test_refuses_a_non_public_run(tmp_path, dataset) -> None:
    _folds(tmp_path, dataset=dataset)
    fn, _ = _forecast(fx.predictions())
    with pytest.raises(NotPublicError, match="synthetic data only"):
        build.build(_settings(tmp_path), fx.gate(), forecast_fn=fn)


def test_refuses_a_fold_of_another_patient_than_the_rule(tmp_path) -> None:
    _folds(tmp_path)
    fn, _ = _forecast(fx.predictions())
    with pytest.raises(build.DemoPatientMismatch, match="s07"):
        build.build(_settings(tmp_path), fx.gate("s07"), forecast_fn=fn)


# 2. embedded series equal the run's stored predictions and inputs (declared rounding)
def test_series_equal_the_runs_predictions(tmp_path) -> None:
    preds = _folds(tmp_path)
    fn, forecast = _forecast(preds[60])
    page = build.build(_settings(tmp_path), fx.gate(), forecast_fn=fn)
    got = build.decode(build.extract_payload(page.read_text()))

    own = {
        h: p[(p.patient_id == fx.PATIENT) & (p.eval_set == "unseen_patients")]
        for h, p in preds.items()
    }
    base = own[60].set_index("ts_utc")
    assert list(got.index) == list(base.index)  # every held-out reading, in time order
    r = build.ROUNDING
    np.testing.assert_array_equal(
        got["glucose_mgdl"], base["glucose_mgdl"].round(r["glucose_mgdl"])
    )
    np.testing.assert_array_equal(
        got["insulin_units"], base["insulin_units"].fillna(0).round(r["insulin_units"])
    )
    np.testing.assert_array_equal(got["carbs_g"], base["carbs_g"].fillna(0).round(r["carbs_g"]))
    minutes = base["day_index"] * 1440 + base["time_of_day_min"]
    np.testing.assert_array_equal(got["minute"], minutes)
    for h, thr in ((60, 0.3), (30, 0.25)):
        run = own[h].set_index("ts_utc").reindex(base.index)
        np.testing.assert_array_equal(got[f"p_{h}"], run["p_cal"].round(r["p_cal"]))
        # alarm from the exact stored probability, the app's rule p_cal >= threshold
        want = (run["p_cal"] >= thr).astype(float).where(run["p_cal"].notna())
        np.testing.assert_array_equal(got[f"alarm_{h}"], want)
        f = forecast.set_index("ts_utc")[f"pred_{h}"].reindex(base.index)
        np.testing.assert_array_equal(got[f"forecast_{h}"], f.round(r["forecast"]))
    meta = build.extract_payload(page.read_text())["meta"]
    assert meta["thresholds"] == {
        "30": {"value": 0.25, "source": "rule"},
        "60": {"value": 0.3, "source": "rule"},
    }
    assert meta["forecast_model"] == "gbt_reg"


# 3. ids in the output are simulated only
def test_ids_are_simulated_only(tmp_path) -> None:
    page, payload, _ = _build(tmp_path)
    assert payload["meta"]["patient"] == fx.PATIENT
    ids = set(re.findall(r"\b[a-z]\d{2}\b", page.read_text()))
    assert ids and all(re.fullmatch(r"s\d{2}", i) for i in ids), ids


def test_a_real_id_in_the_predictions_is_refused(tmp_path) -> None:
    bad = fx.predictions().assign(patient_id=lambda d: d.patient_id.str.replace("s", "p"))
    fx.make_fold(tmp_path / "demo_gbt", 60, preds=bad)
    fx.make_fold(tmp_path / "demo_gbt_h30", 30)
    fn, _ = _forecast(fx.predictions())
    with pytest.raises(DatasetMismatchError):
        build.build(_settings(tmp_path), fx.gate(), forecast_fn=fn)


# 4. two builds are byte-identical
def test_two_builds_are_byte_identical(tmp_path) -> None:
    a, _, _ = _build(tmp_path, tmp_path / "a")
    b, _, _ = _build(tmp_path, tmp_path / "b")
    files_a = sorted(p.relative_to(a.parent) for p in a.parent.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b.parent) for p in b.parent.rglob("*") if p.is_file())
    assert files_a == files_b and files_a
    for rel in files_a:
        assert (a.parent / rel).read_bytes() == (b.parent / rel).read_bytes(), rel


# 5. the page carries the label, offline, under the size cap
LABEL = (
    "Simulated type 2 diabetes patient. The simulator does not yet produce realistic lows "
    "across patients (coverage gate failed), so this shows how the pipeline works, not "
    "clinical skill."
)


def test_page_carries_the_label_and_stays_small(tmp_path) -> None:
    page, payload, _ = _build(tmp_path)
    html = page.read_text()
    assert build.LABEL == LABEL
    assert html.count(LABEL) >= 2  # banner and chart caption
    assert payload["meta"]["label"] == LABEL
    assert page.stat().st_size < build.MAX_BYTES == 2_000_000
    # no network fetch: no external script, stylesheet or font
    assert not re.search(r"<(script|link)[^>]+(src|href)=\"?https?:", html)


def test_an_oversized_page_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "MAX_BYTES", 1000)
    with pytest.raises(build.PageTooLarge):
        _build(tmp_path)


# 7. Spec change (rule 7, 2026-12-02): the headline quotes the public BrisT1D-Open aggregate
# file (docs/public/open_headline.json, exported), never the README and never computed on the
# page. Kaggle-copy numbers are never on the page; the export's Kaggle-value guard checks that.
RATE_LABELS = {"5min": "5-min sensors", "15min": "15-min sensors", "all_mixture": "all 18"}
QUOTED = ("sensitivity", "lead_median_min", "false_alarms_per_day", "ppv")


def _open_json() -> dict:
    return json.loads(OPEN_JSON.read_text())


def _real_patients_block(html: str) -> str:
    m = re.search(r'<div id="real-patients">(.*?)<!-- /real-patients -->', html, re.S)
    assert m, "no real-patients block"
    return m.group(1)


def test_headline_reads_the_open_json() -> None:
    data = _open_json()
    hl = build.open_headline(OPEN_JSON)
    assert set(hl["rates"]) == set(RATE_LABELS)
    for rate in RATE_LABELS:
        for k in QUOTED:
            assert hl["rates"][rate][k] == data["alarm"]["gbt_60min"][rate][k], (rate, k)
        assert hl["rates"][rate]["patients"] == data["alarm"]["gbt_60min"][rate]["patients"]
    assert hl["attribution"] == data["about"]["attribution"]


def test_page_quotes_the_open_headline_when_switched_on(tmp_path) -> None:
    page, payload, _ = _build(tmp_path, brist1d_headline=True)
    html = page.read_text()
    assert payload["meta"]["headline"] == build.open_headline(OPEN_JSON)
    block = _real_patients_block(html)
    for rate, label in RATE_LABELS.items():
        assert label in block, label
        cells = _open_json()["alarm"]["gbt_60min"][rate]
        for k in ("sensitivity", "false_alarms_per_day", "ppv"):
            assert f"{cells[k]:.3f}" in block, (rate, k)
    assert "mixture" in block  # the 18-patient row is labelled as a mixture of the two rates
    assert "BrisT1D-Open" in block and "CC BY 4.0" in block
    assert "https://doi.org/10.5523/bris.33z5jc8fa6tob21ptrugzqog08" in block
    assert "creativecommons.org/licenses/by/4.0" in block
    # every decimal in the block is a value of the JSON (numbers or its about text)
    allowed = _json_numbers(_open_json())
    for tok in re.findall(r"(?<![\d.])\d+\.\d+(?!\d)", _strip_links(block)):
        assert float(tok) in allowed, tok
    assert "permission" not in html  # the old "held back pending permission" text is gone
    assert "findings" not in block  # findings are Kaggle v1.1 results and not exported


def test_default_page_carries_no_open_numbers(tmp_path) -> None:
    page, payload, _ = _build(tmp_path, headline_json=tmp_path / "absent.json")  # never read
    html = page.read_text()
    assert build.DemoSettings.model_fields["brist1d_headline"].default is False
    assert payload["meta"]["headline"] is None
    assert 'id="real-patients"' not in html
    assert "permission" not in html


def test_config_turns_the_headline_on() -> None:
    settings = build.load_settings(fx.CONFIG)
    assert settings.brist1d_headline is True
    assert settings.headline_json == Path("docs/public/open_headline.json")


def _strip_links(text: str) -> str:
    text = re.sub(r"https?://\S+?(?=[\s\"'<)])", " ", text)
    return text.replace("CC BY 4.0", " ")


def _json_numbers(data) -> set[float]:
    out: set[float] = set()
    if isinstance(data, dict):
        for v in data.values():
            out |= _json_numbers(v)
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        out.add(float(data))
    elif isinstance(data, str):
        out |= {float(x) for x in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?!\d)", _strip_links(data))}
    return out
