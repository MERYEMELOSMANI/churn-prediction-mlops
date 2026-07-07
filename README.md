# Telco Customer Churn — MLOps Pipeline

Predicts customer churn on the IBM Telco Customer Churn dataset, built as a production
system rather than a notebook: **DVC** for data/pipeline versioning, **MLflow** for
experiment tracking and a model registry, **FastAPI** for serving, **Docker** for
containerization, and a standalone **drift-monitoring** script.

**Result:** ROC-AUC 0.842 (RandomForest, 5-fold CV) · 80.2% recall at the tuned decision
threshold · full pipeline reproducible with one command (`dvc repro`).

## Contents

- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Project layout](#project-layout)
- [Quickstart](#quickstart)
- [Running the pipeline](#running-the-pipeline)
- [Cloud remote (DVC + MLflow on S3)](#cloud-remote-dvc--mlflow-on-s3)
- [API](#api)
- [Drift monitoring](#drift-monitoring)
- [Docker](#docker)
- [Tests](#tests)
- [Dashboard](#dashboard)
- [Future work](#future-work)

## Architecture

```
data/raw (Telco CSV)
      │  dvc stage: prepare
      ▼
data/interim/cleaned.csv
      │  dvc stage: featurize_split
      ▼
data/processed/{train,test}.csv, reference_stats.json
      │  dvc stage: train  ──────────► MLflow (params, metrics, model artifact)
      ▼
models/{model.pkl, preprocessor.pkl}   (local fallback artifacts)
      │  dvc stage: evaluate
      ▼
reports/{metrics.json, confusion_matrix.png, roc_curve.png}

FastAPI (/predict, /health, /model-info)
  └─ loads model: MLflow registry @production → MLFLOW_RUN_ID → local fallback

reports/predictions_log.csv ──► drift.py (KS-test / PSI vs. reference_stats.json)
                                   └─► reports/drift/drift_report_*.json
```

## Design decisions

- **Class imbalance (~26% churn)**: handled via `class_weight="balanced"` on both
  candidate models, not SMOTE — SMOTE interpolates one-hot-encoded categorical vectors,
  which isn't well-founded, and this level of imbalance doesn't warrant it.
- **Primary metric: ROC-AUC** (threshold-independent, used to pick the winning
  model/run), with the serving decision threshold separately tuned to maximize F1 —
  a missed churner (false negative) costs more than a wasted retention offer (false
  positive), so precision/accuracy alone would be misleading.
- **DVC and MLflow track metrics independently, on purpose**: DVC tracks pipeline
  reproducibility (`dvc repro`, `dvc metrics show`), MLflow tracks experiment history
  across runs. The overlap on `reports/metrics.json` vs. MLflow's logged metrics is
  intentional redundancy, not duplication to clean up.
- **MLflow backend store is SQLite, not the default file store**, because the Model
  Registry requires a real backend store — the local `./mlruns` file store used in early
  development can't support registry aliases/versions.
- **Registry aliases (`@production`)**, not the legacy numbered Stages API — current
  MLflow best practice (2.9+).
- **3-tier model loading in the API** (registry alias → explicit run_id → local
  DVC-tracked fallback): the API must never fail to start just because MLflow/S3 is
  unreachable. `/model-info` reports which tier is active.
- **Drift: KS-test for numeric features, PSI (not chi-square) for categorical** — PSI
  gives a continuous severity score with standard interpretation bands (<0.1 none,
  0.1–0.25 moderate, >0.25 major), which is the industry-standard way to report
  monitoring severity rather than a binary reject/fail-to-reject p-value.

## Project layout

```
src/churn/
  data/{prepare.py, split.py}       # DVC stages: raw -> cleaned -> train/test split
  features/preprocessing.py         # shared ColumnTransformer (train + serve identically)
  models/{train.py, evaluate.py, registry.py}
  api/{main.py, schemas.py, logging_utils.py}
  monitoring/drift.py
scripts/simulate_drift.py           # demo helper: perturbs test.csv to show drift
dvc.yaml, params.yaml               # pipeline DAG + all tunables
Dockerfile, docker-compose.yml
tests/
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements-dev.txt

dvc repro                         # prepare -> featurize_split -> train -> evaluate
pytest                            # 12 tests, no network required

uvicorn churn.api.main:app --reload   # serves on http://127.0.0.1:8000
```

Then `curl http://127.0.0.1:8000/health` in another terminal, or open the [dashboard](#dashboard).

## Running the pipeline

```bash
dvc repro          # runs prepare -> featurize_split -> train -> evaluate end-to-end
dvc dag             # visualize the pipeline graph
dvc metrics show    # view reports/metrics.json
```

Local experiment tracking: `mlflow ui` (reads the default `./mlruns` file store) shows
every run's params, metrics, and the logged model artifact.

Sample result on this dataset (RandomForest, `class_weight=balanced`):

```json
{
  "roc_auc": 0.842,
  "pr_auc": 0.652,
  "tuned_threshold": { "threshold": 0.45, "precision": 0.524, "recall": 0.802, "f1": 0.634 }
}
```

## Cloud remote (DVC + MLflow on S3)

```bash
dvc remote add -d s3remote s3://<bucket>/dvc-store
dvc push

mlflow server --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root s3://<bucket>/mlflow-artifacts --host 127.0.0.1 --port 5000
python -m churn.models.registry --register --alias production
```

The API and DVC pipeline work fully offline by default (see "3-tier model loading"
above) — pointing `MLFLOW_TRACKING_URI` at a server like this, and configuring a DVC
remote, is what upgrades the project from local-only to a shared, versioned cloud setup
without changing any application code.

## API

```bash
uvicorn churn.api.main:app --reload
```

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5, "TotalCharges": 171.0
}'
# {"churn_probability":0.839,"churn_prediction":"Yes"}
```

A new, fresh-tenure, month-to-month, fiber, electronic-check customer (a classic
high-risk profile) scores 84% churn probability; a 5-year, two-year-contract,
auto-pay customer scores 3.6% — the model discriminates sensibly on known churn drivers.

## Drift monitoring

```bash
python -m churn.monitoring.drift --input reports/predictions_log.csv \
  --reference data/processed/reference_stats.json --output reports/drift/
```

Demo (`scripts/simulate_drift.py` perturbs a copy of the test set to simulate a
pricing change + fiber/streaming promotion):

**Clean baseline** (unmodified test set): `0/19 features drifted (0%) ->
dataset_drift_detected=False`

**Simulated drift event**: `8/19 features drifted (42%) -> dataset_drift_detected=True`
— correctly flags `MonthlyCharges`, `tenure`, `Contract`, `InternetService`,
`StreamingTV`, `StreamingMovies`, `PaperlessBilling`, `PaymentMethod`, the exact
features perturbed. Exits non-zero on detected drift (cron/CI-friendly).

Pass `--label clean` / `--label drifted` to also write a stable-named copy
(`reports/drift/drift_clean.json`, `drift_drifted.json`) alongside the timestamped audit
trail — the dashboard (see below) fetches these fixed paths:

```bash
python -m churn.monitoring.drift --input data/processed/test.csv \
  --reference data/processed/reference_stats.json --output reports/drift/ --label clean
python scripts/simulate_drift.py
python -m churn.monitoring.drift --input data/processed/test_drifted.csv \
  --reference data/processed/reference_stats.json --output reports/drift/ --label drifted
```

## Docker

```bash
docker compose up api                  # serving API only
docker compose --profile demo up       # + local MLflow UI backed by SQLite
```

The image ships the local-fallback model artifacts, so the container serves
predictions with zero external connectivity as its baseline. AWS credentials are
mounted read-only from `~/.aws`, never baked into the image.

## Tests

```bash
pytest
```

Covers: Telco-specific data cleaning quirks (blank `TotalCharges` at `tenure==0`),
API endpoints via `TestClient` (forced onto the local-fallback tier, no network
dependency), and the KS/PSI drift-detection helpers directly.

## Dashboard

`reports/dashboard.html` is a static HTML/CSS/JS dashboard (model performance, drift
monitoring, and a live prediction form) that loads its data from `reports/dashboard_data.json`
and `reports/drift/drift_{clean,drifted}.json` via `fetch` — nothing is hardcoded. Those
files are produced by `dvc repro` (evaluate stage) and by running the drift CLI with
`--label clean` / `--label drifted` (see the Drift monitoring section above).

Browsers block `fetch` of local files opened directly (`file://`), so serve the folder
over HTTP first:

```bash
python -m http.server 8000
```

then open `http://localhost:8000/reports/dashboard.html`. The live-prediction form still
needs the API running separately (`uvicorn churn.api.main:app --reload`) — see the API
section above.

## Future work

- XGBoost/LightGBM as a third model candidate.
- GitHub Actions CI running `pytest` on push.

## License

MIT — see [LICENSE](LICENSE).
