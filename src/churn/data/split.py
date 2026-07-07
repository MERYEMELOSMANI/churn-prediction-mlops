import json

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import (
    CLEANED_DATA_PATH,
    REFERENCE_STATS_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    load_params,
)
from churn.features.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES

REFERENCE_SAMPLE_SIZE = 1000


def build_reference_stats(train_df: pd.DataFrame) -> dict:
    numeric_stats = {
        col: train_df[col].sample(n=min(REFERENCE_SAMPLE_SIZE, len(train_df)), random_state=42).tolist()
        for col in NUMERIC_FEATURES
    }
    categorical_stats = {
        col: train_df[col].value_counts(normalize=True).to_dict() for col in CATEGORICAL_FEATURES
    }
    return {"numeric": numeric_stats, "categorical": categorical_stats}


def main() -> None:
    params = load_params()
    df = pd.read_csv(CLEANED_DATA_PATH)

    train_df, test_df = train_test_split(
        df,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"],
        stratify=df[params["split"]["target_column"]],
    )

    TRAIN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    reference_stats = build_reference_stats(train_df)
    with open(REFERENCE_STATS_PATH, "w") as f:
        json.dump(reference_stats, f, indent=2)

    print(f"Train: {len(train_df)} rows -> {TRAIN_DATA_PATH}")
    print(f"Test:  {len(test_df)} rows -> {TEST_DATA_PATH}")
    print(f"Reference stats -> {REFERENCE_STATS_PATH}")


if __name__ == "__main__":
    main()
