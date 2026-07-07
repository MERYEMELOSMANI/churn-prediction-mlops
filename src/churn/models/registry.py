import argparse
import logging
from typing import Callable

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from churn.config import (
    MODEL_PATH,
    MODEL_PRODUCTION_ALIAS,
    MODEL_REGISTRY_NAME,
    PREPROCESSOR_PATH,
    get_mlflow_experiment_name,
    get_mlflow_run_id,
    get_mlflow_tracking_uri,
)

logger = logging.getLogger(__name__)


class ModelWrapper:
    def __init__(
        self,
        predict_proba_fn: Callable[[pd.DataFrame], np.ndarray],
        source: str,
        model_name: str | None = None,
        model_version: str | None = None,
        run_id: str | None = None,
    ):
        self._predict_proba_fn = predict_proba_fn
        self.source = source
        self.model_name = model_name
        self.model_version = model_version
        self.run_id = run_id

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_proba_fn(X)


def _load_local_fallback() -> ModelWrapper:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    def _predict(X: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(preprocessor.transform(X))

    return ModelWrapper(_predict, source="local_fallback")


def load_production_model() -> ModelWrapper:
    """3-tier fallback: registry alias -> explicit run_id -> local DVC-tracked artifacts.

    Never raises: if the registry/run_id tiers are unreachable, silently falls
    back so the API can always start and serve, even fully offline.
    """
    tracking_uri = get_mlflow_tracking_uri()
    if tracking_uri:
        try:
            mlflow.set_tracking_uri(tracking_uri)
            client = MlflowClient()
            mv = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, MODEL_PRODUCTION_ALIAS)
            model_uri = f"models:/{MODEL_REGISTRY_NAME}@{MODEL_PRODUCTION_ALIAS}"
            pipeline = mlflow.sklearn.load_model(model_uri)
            return ModelWrapper(
                pipeline.predict_proba,
                source="registry",
                model_name=MODEL_REGISTRY_NAME,
                model_version=mv.version,
                run_id=mv.run_id,
            )
        except Exception as exc:
            logger.warning("Could not load model from MLflow registry (%s); trying next tier.", exc)

    run_id = get_mlflow_run_id()
    if run_id:
        try:
            pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
            return ModelWrapper(pipeline.predict_proba, source="run_id", run_id=run_id)
        except Exception as exc:
            logger.warning("Could not load model from MLFLOW_RUN_ID=%s (%s); trying next tier.", run_id, exc)

    logger.info("Loading local fallback model from %s / %s", MODEL_PATH, PREPROCESSOR_PATH)
    return _load_local_fallback()


def register_best_run(alias: str = MODEL_PRODUCTION_ALIAS) -> None:
    tracking_uri = get_mlflow_tracking_uri()
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI must be set to register a model.")
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(get_mlflow_experiment_name())
    if experiment is None:
        raise RuntimeError(f"No MLflow experiment found for {get_mlflow_experiment_name()!r}")

    runs = client.search_runs(
        [experiment.experiment_id],
        order_by=["metrics.cv_roc_auc_mean DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No runs found to register.")
    best_run = runs[0]

    model_uri = f"runs:/{best_run.info.run_id}/model"
    mv = mlflow.register_model(model_uri, MODEL_REGISTRY_NAME)
    client.set_registered_model_alias(MODEL_REGISTRY_NAME, alias, mv.version)
    print(
        f"Registered {MODEL_REGISTRY_NAME} v{mv.version} from run "
        f"{best_run.info.run_id} (cv_roc_auc_mean={best_run.data.metrics.get('cv_roc_auc_mean')}), "
        f"aliased @{alias}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true", help="Register the best run's model")
    parser.add_argument("--alias", default=MODEL_PRODUCTION_ALIAS, help="Alias to assign, e.g. 'production'")
    args = parser.parse_args()

    if args.register:
        register_best_run(alias=args.alias)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
