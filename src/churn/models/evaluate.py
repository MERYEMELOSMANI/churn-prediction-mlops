import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from churn.config import (
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    REPORTS_DIR,
    ROC_CURVE_PATH,
    TEST_DATA_PATH,
    load_params,
)
from churn.features.preprocessing import split_features_target

DASHBOARD_DATA_PATH = REPORTS_DIR / "dashboard_data.json"


def find_best_f1_threshold(y_true, y_proba) -> float:
    thresholds = np.linspace(0.05, 0.95, 19)
    scores = [f1_score(y_true, (y_proba >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def metrics_at_threshold(y_true, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def main() -> None:
    params = load_params()
    df = pd.read_csv(TEST_DATA_PATH)
    X_test, y_test = split_features_target(df, params["split"]["target_column"])

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    X_test_transformed = preprocessor.transform(X_test)
    y_proba = model.predict_proba(X_test_transformed)[:, 1]

    default_threshold = params["evaluate"]["decision_threshold"]
    tuned_threshold = find_best_f1_threshold(y_test, y_proba)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "default_threshold": metrics_at_threshold(y_test, y_proba, default_threshold),
        "tuned_threshold": metrics_at_threshold(y_test, y_proba, tuned_threshold),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    y_pred_tuned = (y_proba >= tuned_threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred_tuned, display_labels=["No churn", "Churn"], ax=ax)
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    fig.tight_layout()
    fig.savefig(ROC_CURVE_PATH)
    plt.close(fig)

    dashboard_data = {
        "n_test": int(len(y_test)),
        "n_positive": int(y_test.sum()),
        "n_negative": int((1 - y_test).sum()),
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "thresholds": {},
        "roc_points": [],
    }
    for name, thr in [("default", default_threshold), ("tuned", tuned_threshold)]:
        y_pred = (y_proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        dashboard_data["thresholds"][name] = {
            **metrics_at_threshold(y_test, y_proba, thr),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    idx = np.linspace(0, len(fpr) - 1, min(40, len(fpr))).astype(int)
    idx = sorted(set(idx.tolist()) | {0, len(fpr) - 1})
    dashboard_data["roc_points"] = [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx]

    tuned = dashboard_data["thresholds"]["tuned"]
    dashboard_data["tuned_operating_point"] = [
        round(tuned["fp"] / (tuned["fp"] + tuned["tn"]), 4),
        round(tuned["tp"] / (tuned["tp"] + tuned["fn"]), 4),
    ]

    with open(DASHBOARD_DATA_PATH, "w") as f:
        json.dump(dashboard_data, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
