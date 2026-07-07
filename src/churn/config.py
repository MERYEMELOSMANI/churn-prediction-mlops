import os
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PARAMS_PATH = PROJECT_ROOT / "params.yaml"

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DRIFT_REPORTS_DIR = REPORTS_DIR / "drift"

RAW_DATA_PATH = DATA_RAW_DIR / "Telco-Customer-Churn.csv"
CLEANED_DATA_PATH = DATA_INTERIM_DIR / "cleaned.csv"
TRAIN_DATA_PATH = DATA_PROCESSED_DIR / "train.csv"
TEST_DATA_PATH = DATA_PROCESSED_DIR / "test.csv"
REFERENCE_STATS_PATH = DATA_PROCESSED_DIR / "reference_stats.json"

MODEL_PATH = MODELS_DIR / "model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

METRICS_PATH = REPORTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = REPORTS_DIR / "roc_curve.png"
PREDICTIONS_LOG_PATH = REPORTS_DIR / "predictions_log.csv"

MODEL_REGISTRY_NAME = "telco-churn-classifier"
MODEL_PRODUCTION_ALIAS = "production"


@lru_cache(maxsize=1)
def load_params() -> dict:
    with open(PARAMS_PATH, "r") as f:
        return yaml.safe_load(f)


def get_mlflow_tracking_uri() -> str | None:
    """None means: no tracking server configured, API should use the local fallback model."""
    return os.environ.get("MLFLOW_TRACKING_URI") or None


def get_mlflow_run_id() -> str | None:
    return os.environ.get("MLFLOW_RUN_ID") or None


def get_mlflow_experiment_name() -> str:
    return load_params()["mlflow"]["experiment_name"]


def predictions_logging_enabled() -> bool:
    return os.environ.get("LOG_PREDICTIONS", "true").strip().lower() in {"1", "true", "yes"}
