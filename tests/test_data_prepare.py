from churn.data.prepare import prepare_data


def test_drops_identifier_column(raw_telco_df):
    cleaned = prepare_data(raw_telco_df, drop_columns=["customerID"])
    assert "customerID" not in cleaned.columns


def test_total_charges_is_numeric_with_no_nans(raw_telco_df):
    cleaned = prepare_data(raw_telco_df, drop_columns=["customerID"])
    assert cleaned["TotalCharges"].dtype.kind in "if"
    assert cleaned["TotalCharges"].isna().sum() == 0


def test_blank_total_charges_at_zero_tenure_filled_with_zero(raw_telco_df):
    cleaned = prepare_data(raw_telco_df, drop_columns=["customerID"])
    zero_tenure_row = cleaned[cleaned["tenure"] == 0].iloc[0]
    assert zero_tenure_row["TotalCharges"] == 0.0


def test_churn_encoded_as_binary_int(raw_telco_df):
    cleaned = prepare_data(raw_telco_df, drop_columns=["customerID"])
    assert set(cleaned["Churn"].unique()) <= {0, 1}
    assert cleaned["Churn"].dtype.kind == "i"
