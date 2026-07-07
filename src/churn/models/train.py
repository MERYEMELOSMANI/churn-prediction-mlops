import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import (
    MODEL_PATH,
    PARAMS_PATH,
    PREPROCESSOR_PATH,
    TRAIN_DATA_PATH,
    get_mlflow_experiment_name,
    load_params,
)
from churn.features.preprocessing import build_preprocessor, split_features_target

MODEL_TYPE_PARAM_KEY = {
    "logistic_regression": "logreg",
    "random_forest": "random_forest",
}


def build_model(train_params: dict):
    model_type = train_params["model_type"]
    class_weight = train_params["class_weight"]
    random_state = train_params["random_state"]

    if model_type == "logistic_regression":
        cfg = train_params["logreg"]
        return LogisticRegression(
            C=cfg["C"],
            max_iter=cfg["max_iter"],
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_type == "random_forest":
        cfg = train_params["random_forest"]
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            class_weight=class_weight,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def main() -> None:
    params = load_params()
    train_params = params["train"]
    model_type = train_params["model_type"]

    df = pd.read_csv(TRAIN_DATA_PATH)
    X_train, y_train = split_features_target(df, params["split"]["target_column"])

    preprocessor = build_preprocessor()
    model = build_model(train_params)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

    mlflow.set_experiment(get_mlflow_experiment_name())
    with mlflow.start_run() as run:
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")

        model_specific_params = {
            f"{model_type}.{k}": v for k, v in train_params[MODEL_TYPE_PARAM_KEY[model_type]].items()
        }
        mlflow.log_params(
            {
                "model_type": model_type,
                "class_weight": train_params["class_weight"],
                "random_state": train_params["random_state"],
                **model_specific_params,
            }
        )
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())

        pipeline.fit(X_train, y_train)

        mlflow.sklearn.log_model(pipeline, artifact_path="model", input_example=X_train.head(3))
        mlflow.log_artifact(str(PARAMS_PATH))

        print(f"MLflow run: {run.info.run_id}  cv_roc_auc={cv_scores.mean():.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline.named_steps["classifier"], MODEL_PATH)
    joblib.dump(pipeline.named_steps["preprocessor"], PREPROCESSOR_PATH)
    print(f"Saved fallback artifacts -> {MODEL_PATH}, {PREPROCESSOR_PATH}")


if __name__ == "__main__":
    main()
