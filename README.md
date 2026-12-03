# CGM Hypoglycemia Early-Warning

Hypoglycemia early-warning on continuous glucose monitor (CGM) data. Given a patient's glucose
trace and their insulin and carb entries, the model outputs a calibrated probability that glucose
will drop below 70 mg/dL in the next 30 and the next 60 minutes, and raises an alarm when that
probability crosses a threshold. A glucose forecast head is graded on the Clarke Error Grid.
Evaluation is clinical first: alarm sensitivity, warning lead time, false alarms per day and
Clarke zones. RMSE comes second.

**Live demo: [anuarimanbayev.github.io/cgm-hypo-warning-public/demo/](https://anuarimanbayev.github.io/cgm-hypo-warning-public/demo/)**
([page source](docs/demo/index.html)). It replays one **simulated** type 2 diabetes patient the
model never trained on. Scrub through time, watch the risk and the alarm, then reveal the next
hour. The simulator does not yet produce realistic lows across patients (it fails its own
coverage gate), so the demo shows how the pipeline works, not clinical skill.

**Real BrisT1D data is never redistributed; the demo uses simulated patients only.**

![Demo page: a simulated type 2 diabetes patient replayed reading by reading](docs/demo-hero.png)

## Results on real patients (BrisT1D-Open)

Measured on **BrisT1D-Open**, the open release of the BrisT1D type 1 diabetes study (University
of Bristol, CC BY 4.0; attribution below). Leave-one-patient-out: each of 18 patients is tested
once, on models trained and calibrated without them. A hypoglycemic event is glucose below
70 mg/dL. Every number here is in [`docs/public/open_headline.json`](docs/public/open_headline.json),
which states how each is computed; aggregates only, pooled over patients.

**Results are split by sensor rate**, because 13 patients wear 5-min sensors and 5 wear 15-min
sensors, and the two behave differently. The "all 18" rows are a mixture of the two, not a
third kind of patient. Clinical columns first.

### Alarm

| run | sensor | patients | sensitivity | lead median (min) | false alarms/day | PPV | PR-AUC | Brier | prevalence |
|---|---|---|---|---|---|---|---|---|---|
| `gbt` 60 min | 5 min | 13 | 0.957 | 15 | 1.072 | 0.447 | 0.581 | 0.028 | 0.047 |
| `gbt` 60 min | 15 min | 5 | 0.441 | 15 | 0.418 | 0.501 | 0.620 | 0.037 | 0.066 |
| `gbt` 60 min | all 18 (mixture) | 18 | 0.799 | 15 | 0.893 | 0.454 | 0.587 | 0.029 | 0.049 |
| `gbt` 30 min | 5 min | 13 | 0.940 | 15 | 1.085 | 0.404 | 0.709 | 0.015 | 0.030 |
| `gbt` 30 min | 15 min | 5 | 0.476 | 15 | 0.480 | 0.479 | 0.724 | 0.021 | 0.046 |
| `gbt` 30 min | all 18 (mixture) | 18 | 0.798 | 15 | 0.919 | 0.416 | 0.713 | 0.015 | 0.032 |
| `hgb` 60 min | 5 min | 13 | 0.948 | 15 | 1.027 | 0.453 | 0.579 | 0.028 | 0.047 |
| `hgb` 60 min | 15 min | 5 | 0.496 | 15 | 0.479 | 0.498 | 0.617 | 0.037 | 0.066 |
| `hgb` 60 min | all 18 (mixture) | 18 | 0.809 | 15 | 0.877 | 0.460 | 0.586 | 0.029 | 0.049 |
| `hgb` 30 min | 5 min | 13 | 0.950 | 15 | 1.107 | 0.402 | 0.709 | 0.015 | 0.030 |
| `hgb` 30 min | 15 min | 5 | 0.448 | 15 | 0.451 | 0.480 | 0.719 | 0.021 | 0.046 |
| `hgb` 30 min | all 18 (mixture) | 18 | 0.796 | 15 | 0.927 | 0.414 | 0.712 | 0.015 | 0.032 |

On 5-min sensors the alarm warns about almost all lows at about one false alarm a day; on
15-min sensors it misses about half, with fewer false alarms. One threshold, chosen on
calibration rows that mix both rates, lands at a different operating point for each.

- **Threshold.** One alarm threshold per fold: the lowest value on a 0.05 grid that keeps the
  calibration rows at no more than 1 false alarm per day. One grid step can move false alarms
  per day by about 25 %, so the operating point is fragile. A per-sensor-rate threshold is
  planned, pre-registered before it is run.
- **Lead time.** The lead median is 15 min in every cell; on 15-min sensors that is one reading
  ahead.
- **Intervals.** `gbt` 60 min over all 18, 95 % patient-bootstrap intervals: sensitivity 0.799 [0.637, 0.935], false alarms/day 0.893 [0.672, 1.131], PPV 0.454 [0.418, 0.488].
  With n = 18 these are indicative, and part of their width is the sensor-rate mixture.

### Glucose forecast, 60 min (Clarke Error Grid)

Cells are **5-min / 15-min / all 18 (mixture)**; reference = CGM 60 minutes later. RMSE last.

| model | A+B % | A+B % below 70 | false lows/day | RMSE (mg/dL) |
|---|---|---|---|---|
| persistence | 96.4 / 94.8 / 96.2 | 16.1 / 48.9 / 23.4 | 3.93 / 2.15 / 3.47 | 44.6 / 48.6 / 45.1 |
| `hgb_reg` | 96.9 / 94.4 / 96.7 | 0.0 / 3.3 / 0.7 | 0.00 / 0.00 / 0.00 | 38.0 / 42.4 / 38.5 |
| `gbt_reg_w10` | 96.8 / 95.3 / 96.7 | 3.3 / 34.2 / 10.1 | 0.13 / 0.76 / 0.29 | 39.1 / 43.7 / 39.6 |

Unweighted regressors almost never keep a reading below 70 in Clarke zones A+B at 60 min on
5-min sensors; on 15-min sensors every model scores higher below 70, persistence included.
`gbt_reg_w10` weights low readings during training. The 30-min table is in the JSON.

**Model battery.** 69 pre-registered model-comparison cells over the 18 patients (paired patient
bootstrap): 32 indistinguishable, 17 with a winner, 12 with a loser, 6 dominated, 2 claims met.
No verdict is drawn per sensor rate.

**Not here:** the data, any per-patient result, any reading or date, any model trained on the
data, and any result from the Kaggle competition copy of BrisT1D, which is "for competition use
only" (see Licence and data).

## How it guards against great-looking but useless models

- **Leakage.** Splits are by patient *and* by time. Features use only information available at
  prediction time; tests perturb future values and assert that no feature changes.
- **Calibration.** A risk of 0.3 should mean about 30 %. Probabilities are calibrated on
  patients or periods the model never trained on.
- **Imbalance.** Lows are rare. Prevalence, PR-AUC, Brier score and the imbalance strategy are
  reported for every run.
- **Clinical metrics first.** Alarms are graded by lead time before a real event and by false
  alarms per day; forecasts by Clarke Error Grid zones, with the hypoglycemic range reported on
  its own.

## Reproduce with your own BrisT1D-Open download

```bash
sudo apt install -y git curl libgomp1          # libgomp1: OpenMP runtime for LightGBM
git clone https://github.com/anuarimanbayev/cgm-hypo-warning-public.git
cd cgm-hypo-warning-public
curl -LsSf https://astral.sh/uv/install.sh | sh  # skip if uv is installed
uv sync --all-extras --all-groups
source .venv/bin/activate
python -m pytest                                  # synthetic fixtures; no data needed
```

Download BrisT1D-Open from data.bris
([doi 10.5523/bris.33z5jc8fa6tob21ptrugzqog08](https://doi.org/10.5523/bris.33z5jc8fa6tob21ptrugzqog08),
CC BY 4.0) and put its CSV files in `data/raw/brist1d_open/`. Then:

```bash
python -m cgm.cli prepare-data --override dataset=bristol_open   # UTC 5-min grid, 18 patients
python -m cgm.cli cv --override dataset=bristol_open             # leave-one-patient-out folds
python -m streamlit run app/streamlit_app.py      # interactive demo on your own runs
```

If you took part in the Kaggle BrisT1D competition, its copy works too (CSVs in `data/raw/`,
the default dataset), under the competition's rules.

No data download is needed for the simulated cohort and the demo page:

```bash
make demo        # simulate the cohort, run the demo patient's fold, build docs/demo/index.html
```

Every setting lives in `config.yaml`; override any key with `--override section.key=value`.

## Layout

```
src/cgm/
  data/        schema, stitching loader, patient + time splits
  features/    lag, rate-of-change, insulin/carbs on board (past only, leakage-tested)
  labels.py    hypo-within-horizon labels; forecast targets
  models/      classifier and forecast registries, calibration
  eval/        Clarke Error Grid (test-first), alarm metrics, LOPO aggregation
  sim/         seeded type 2 diabetes simulator (same schema)
  demo/        the static demo page builder (simulated runs only)
app/           Streamlit demo (CGM_APP_PUBLIC=1 lists simulated data only)
tests/         synthetic fixtures; runs without real data
```

## Licence and data

Code: MIT (see [LICENSE](LICENSE)).

Data: the results above use **BrisT1D-Open**, published on data.bris, the University of
Bristol Data Repository, under the Creative Commons Attribution 4.0 licence
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):

> Sam Gordon James, Miranda Armstrong, Aisling O'Kane, Harry Emerson, Zahraa Abdallah (2025):
> BrisT1D-Open Dataset. University of Bristol.
> https://doi.org/10.5523/bris.33z5jc8fa6tob21ptrugzqog08

Changes made: naive Europe/London timestamps converted to UTC; the autumn DST hour dropped (its
two passes cannot be told apart); readings binned right-closed onto a 5-min grid; one
participant's rows after a 15-min to 5-min sensor switch dropped; 18 of 20 participants kept
(pump insulin covers at least half of their glucose slots), because missing insulin must never
read as 0 units. The data itself is not redistributed.

The project was first developed on the Kaggle copy of the same study, through the "BrisT1D Blood
Glucose Prediction Competition".
Dataset paper: Gordon James S. et al., *The BrisT1D Dataset*, arXiv:2507.17757.
Competition: Gordon James S, Armstrong MEG, O'Kane AA, Emerson H, Abdallah ZS, BrisT1D Blood
Glucose Prediction Competition, Kaggle, 2024, https://kaggle.com/competitions/brist1d.

The Kaggle competition rules (BrisT1D Blood Glucose Prediction Competition, University of
Bristol) govern the competition copy:

> "You may access and use the Competition Data for competition use only, including for
> participating in the Competition and on Kaggle.com forums."

> "You agree not to transmit, duplicate, publish, redistribute or otherwise provide or make
> available the Competition Data to any party not participating in the Competition."

Because of those rules, no result computed from the Kaggle copy is published here. To
reproduce, get the data yourself, under whichever of the two licences applies to your copy.

This repository contains no BrisT1D data, no per-reading traces, no per-patient results, and no
model weights or predictions trained on it; the only real-patient numbers are the BrisT1D-Open
aggregates above. Real BrisT1D data is never redistributed; the demo uses simulated patients
only.

This public repository is an audited snapshot of a private development repository.
In its history, each commit names the source commit it was exported from.
