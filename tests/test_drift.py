import numpy as np
import pandas as pd

from churn.monitoring.drift import population_stability_index, run_drift_check


def _reference_stats():
    rng = np.random.default_rng(0)
    return {
        "numeric": {"tenure": rng.normal(30, 10, size=500).tolist()},
        "categorical": {"Contract": {"Month-to-month": 0.5, "One year": 0.3, "Two year": 0.2}},
    }


DRIFT_PARAMS = {
    "numeric_ks_alpha": 0.05,
    "categorical_psi_threshold": 0.2,
    "drift_share_threshold": 0.3,
}


def test_no_drift_when_sampled_from_same_distribution():
    reference_stats = _reference_stats()
    rng = np.random.default_rng(1)
    current_df = pd.DataFrame(
        {
            "tenure": rng.normal(30, 10, size=200),
            "Contract": rng.choice(
                ["Month-to-month", "One year", "Two year"], size=200, p=[0.5, 0.3, 0.2]
            ),
        }
    )

    report = run_drift_check(reference_stats, current_df, DRIFT_PARAMS)

    assert report["dataset_drift_detected"] is False


def test_drift_detected_for_obviously_shifted_data():
    reference_stats = _reference_stats()
    current_df = pd.DataFrame(
        {
            "tenure": [500.0] * 200,
            "Contract": ["Two year"] * 200,
        }
    )

    report = run_drift_check(reference_stats, current_df, DRIFT_PARAMS)

    assert report["dataset_drift_detected"] is True


def test_psi_is_zero_for_identical_distributions():
    reference_props = {"a": 0.5, "b": 0.5}
    current_series = pd.Series(["a"] * 50 + ["b"] * 50)
    psi = population_stability_index(reference_props, current_series)
    assert abs(psi) < 1e-6
