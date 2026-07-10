import logging
from contextlib import asynccontextmanager
from typing import Union

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from churn.api.logging_utils import log_prediction_input
from churn.api.schemas import CustomerFeatures, ModelInfo, PredictionResult
from churn.config import load_params, predictions_logging_enabled
from churn.models.registry import ModelWrapper, load_production_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_model: ModelWrapper | None = None
_decision_threshold: float = 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _decision_threshold
    _model = load_production_model()
    _decision_threshold = load_params()["evaluate"]["decision_threshold"]
    logger.info("Loaded model from tier: %s", _model.source)
    yield


app = FastAPI(title="Telco Churn Prediction API", lifespan=lifespan)

# Permissive CORS so the static dashboard (opened via file:// or a local static
# server) can call this API directly from the browser during local demos.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    return ModelInfo(
        model_source=_model.source,
        model_name=_model.model_name,
        model_version=str(_model.model_version) if _model.model_version is not None else None,
        run_id=_model.run_id,
        decision_threshold=_decision_threshold,
    )


def _to_dataframe(items: list[CustomerFeatures]) -> pd.DataFrame:
    return pd.DataFrame([item.model_dump() for item in items])


@app.post("/predict")
def predict(payload: Union[CustomerFeatures, list[CustomerFeatures]]):
    items = payload if isinstance(payload, list) else [payload]
    if not items:
        raise HTTPException(status_code=422, detail="Prediction batch must contain at least one customer.")
    X = _to_dataframe(items)
    probabilities = _model.predict_proba(X)[:, 1]

    results = []
    for item, proba in zip(items, probabilities):
        proba = float(proba)
        prediction = "Yes" if proba >= _decision_threshold else "No"
        if predictions_logging_enabled():
            log_prediction_input(item)
        results.append(PredictionResult(churn_probability=proba, churn_prediction=prediction))

    return results if isinstance(payload, list) else results[0]
