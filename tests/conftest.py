import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def raw_telco_df() -> pd.DataFrame:
    """A tiny synthetic frame replicating the real dataset's known quirks."""
    return pd.DataFrame(
        {
            "customerID": ["0001-AAA", "0002-BBB", "0003-CCC"],
            "gender": ["Female", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0],
            "Partner": ["Yes", "No", "Yes"],
            "Dependents": ["No", "No", "Yes"],
            "tenure": [0, 24, 5],
            "PhoneService": ["Yes", "Yes", "No"],
            "MultipleLines": ["No", "Yes", "No phone service"],
            "InternetService": ["DSL", "Fiber optic", "No"],
            "OnlineSecurity": ["No", "Yes", "No internet service"],
            "OnlineBackup": ["Yes", "No", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No internet service"],
            "TechSupport": ["No", "No", "No internet service"],
            "StreamingTV": ["No", "Yes", "No internet service"],
            "StreamingMovies": ["No", "Yes", "No internet service"],
            "Contract": ["Month-to-month", "Two year", "One year"],
            "PaperlessBilling": ["Yes", "No", "Yes"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)"],
            "MonthlyCharges": [29.85, 56.95, 20.05],
            # blank string for the tenure == 0 row, the real dataset's known quirk
            "TotalCharges": [" ", "1366.8", "100.25"],
            "Churn": ["Yes", "No", "No"],
        }
    )


@pytest.fixture
def valid_customer_payload() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 55.5,
        "TotalCharges": 660.0,
    }


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    """TestClient forced onto the tier-3 local fallback model (no network/MLflow dependency)."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.setenv("LOG_PREDICTIONS", "false")

    import joblib
    from sklearn.linear_model import LogisticRegression

    from churn.features.preprocessing import build_preprocessor, split_features_target

    train_df = pd.DataFrame(
        [
            {**_base_row(), "Churn": "Yes" if i % 3 == 0 else "No", "tenure": i}
            for i in range(1, 21)
        ]
    )
    train_df["Churn"] = train_df["Churn"].map({"Yes": 1, "No": 0})
    X, y = split_features_target(train_df, "Churn")

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    model = LogisticRegression(max_iter=1000).fit(X_transformed, y)

    model_path = tmp_path / "model.pkl"
    preprocessor_path = tmp_path / "preprocessor.pkl"
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)

    monkeypatch.setattr("churn.config.MODEL_PATH", model_path)
    monkeypatch.setattr("churn.config.PREPROCESSOR_PATH", preprocessor_path)
    monkeypatch.setattr("churn.models.registry.MODEL_PATH", model_path)
    monkeypatch.setattr("churn.models.registry.PREPROCESSOR_PATH", preprocessor_path)

    from fastapi.testclient import TestClient

    from churn.api.main import app

    with TestClient(app) as client:
        yield client


def _base_row() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 55.5,
        "TotalCharges": 660.0,
    }
