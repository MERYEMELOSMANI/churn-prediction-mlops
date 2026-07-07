import pandas as pd

from churn.config import CLEANED_DATA_PATH, RAW_DATA_PATH, load_params


def prepare_data(df: pd.DataFrame, drop_columns: list[str]) -> pd.DataFrame:
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    # Blank-string TotalCharges rows correspond exactly to tenure == 0 (brand-new,
    # not yet billed customers) -> 0.0 is the semantically correct fill, not a median/mean.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    return df


def main() -> None:
    params = load_params()
    df = pd.read_csv(RAW_DATA_PATH)
    cleaned = prepare_data(df, drop_columns=params["prepare"]["drop_columns"])
    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"Wrote {len(cleaned)} rows to {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()
