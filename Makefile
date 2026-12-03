.PHONY: setup prepare train evaluate cv battery simulate test lint format app check-data demo

CONFIG ?= config.yaml
RUN ?= artifacts/gbt_baseline
CV_ARGS ?=
VENV := .venv
PY := $(VENV)/bin/python
TORCH_CPU := https://download.pytorch.org/whl/cpu

# Uses uv when available (CPU torch index is configured in pyproject.toml),
# otherwise a plain venv with pip and an explicit CPU torch install.
setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV) && uv pip install --python $(PY) -e ".[dev]"; \
	else \
		python3 -m venv $(VENV) && $(PY) -m pip install --upgrade pip && \
		$(PY) -m pip install torch --index-url $(TORCH_CPU) && \
		$(PY) -m pip install -e ".[dev]"; \
	fi
	@echo "Activate with: source $(VENV)/bin/activate"

check-data:
	$(PY) scripts/check_data.py --config $(CONFIG)

prepare:
	$(PY) -m cgm.cli prepare-data --config $(CONFIG)

train:
	$(PY) -m cgm.cli train --config $(CONFIG)

evaluate:
	$(PY) -m cgm.cli evaluate --config $(CONFIG) --run $(RUN)

# e.g. make cv CV_ARGS="--override run.name=all_hgb --override model.name=hgb --jobs 3"
cv:
	$(PY) -m cgm.cli cv --config $(CONFIG) $(CV_ARGS)

# e.g. make battery BATTERY_ARGS="--folds p05 --families all"
battery:
	$(PY) -m cgm.cli battery --config $(CONFIG) $(BATTERY_ARGS)

# seeded T2DM cohort (simulated data; git-ignored under data/sim/)
# e.g. make simulate SIM_ARGS="--override sim.preset=enriched --out data/sim/enriched"
simulate:
	$(PY) -m cgm.cli simulate --config $(CONFIG) $(SIM_ARGS)

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

format:
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

app:
	$(PY) -m streamlit run app/streamlit_app.py

# Static demo page from one simulated patient (v2.0/public-demo): regenerate the simulated
# cohort, pick the patient by the demo rule (coverage_gate.json only), run its LOPO fold at
# 60 and 30 min, build docs/demo/index.html. A simulator change is "edit config, make demo".
DEMO_DS := --override dataset=sim_t2dm
demo:
	$(PY) -m cgm.cli prepare-data --config $(CONFIG) $(DEMO_DS)
	PID=$$($(PY) -m cgm.cli demo-page --config $(CONFIG) --select-patient) && \
	$(PY) -m cgm.cli cv --config $(CONFIG) $(DEMO_DS) --override run.name=demo_gbt --folds $$PID && \
	$(PY) -m cgm.cli cv --config $(CONFIG) $(DEMO_DS) --override run.name=demo_gbt_h30 \
		--override model.horizon_min=30 --folds $$PID
	$(PY) -m cgm.cli demo-page --config $(CONFIG)
