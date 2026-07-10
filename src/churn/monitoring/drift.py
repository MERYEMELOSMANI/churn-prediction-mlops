import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from churn.config import DRIFT_REPORTS_DIR, REFERENCE_STATS_PATH, load_params
from churn.features.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def population_stability_index(reference_props: dict, current_series: pd.Series) -> float:
    current_props = current_series.value_counts(normalize=True).to_dict()
    categories = set(reference_props) | set(current_props)

    psi = 0.0
    epsilon = 1e-4  # avoid log(0) / division-by-zero for unseen categories
    for category in categories:
        ref_p = reference_props.get(category, 0.0) or epsilon
        cur_p = current_props.get(category, 0.0) or epsilon
        psi += (cur_p - ref_p) * np.log(cur_p / ref_p)
    return float(psi)


def check_numeric_drift(feature: str, reference_values: list, current_series: pd.Series, alpha: float) -> dict:
    statistic, p_value = ks_2samp(reference_values, current_series.dropna())
    return {
        "feature": feature,
        "type": "numeric",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "drifted": bool(p_value < alpha),
    }


def check_categorical_drift(feature: str, reference_props: dict, current_series: pd.Series, threshold: float) -> dict:
    psi = population_stability_index(reference_props, current_series)
    return {
        "feature": feature,
        "type": "categorical",
        "statistic": psi,
        "drifted": bool(psi > threshold),
    }


def run_drift_check(reference_stats: dict, current_df: pd.DataFrame, drift_params: dict) -> dict:
    if current_df.empty:
        raise ValueError("Cannot check drift against an empty current-data batch (0 rows).")

    feature_results = []

    for feature in NUMERIC_FEATURES:
        if feature in current_df.columns and feature in reference_stats["numeric"]:
            feature_results.append(
                check_numeric_drift(
                    feature,
                    reference_stats["numeric"][feature],
                    current_df[feature],
                    drift_params["numeric_ks_alpha"],
                )
            )

    for feature in CATEGORICAL_FEATURES:
        if feature in current_df.columns and feature in reference_stats["categorical"]:
            feature_results.append(
                check_categorical_drift(
                    feature,
                    reference_stats["categorical"][feature],
                    current_df[feature],
                    drift_params["categorical_psi_threshold"],
                )
            )

    drifted_count = sum(1 for r in feature_results if r["drifted"])
    drifted_share = drifted_count / len(feature_results) if feature_results else 0.0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_features_checked": len(feature_results),
        "n_features_drifted": drifted_count,
        "drifted_share": drifted_share,
        "dataset_drift_detected": drifted_share > drift_params["drift_share_threshold"],
        "features": feature_results,
    }


def print_report(report: dict) -> None:
    print(f"{'feature':<20} {'type':<12} {'statistic':>10}   drifted")
    print("-" * 55)
    for r in report["features"]:
        print(f"{r['feature']:<20} {r['type']:<12} {r['statistic']:>10.4f}   {'YES' if r['drifted'] else 'no'}")
    print("-" * 55)
    print(
        f"{report['n_features_drifted']}/{report['n_features_checked']} features drifted "
        f"({report['drifted_share']:.0%}) -> "
        f"dataset_drift_detected={report['dataset_drift_detected']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check incoming data for drift vs. the training reference distribution.")
    parser.add_argument("--input", required=True, help="CSV of incoming data to check (e.g. reports/predictions_log.csv)")
    parser.add_argument("--reference", default=str(REFERENCE_STATS_PATH), help="Path to reference_stats.json")
    parser.add_argument("--output", default=str(DRIFT_REPORTS_DIR), help="Directory to write the JSON drift report")
    parser.add_argument(
        "--label",
        help="If set, also write a stable-named copy (drift_<label>.json) alongside the timestamped "
        "report, for tools (e.g. the dashboard) that need a fixed URL rather than a timestamped one.",
    )
    args = parser.parse_args()

    with open(args.reference) as f:
        reference_stats = json.load(f)
    current_df = pd.read_csv(args.input)

    drift_params = load_params()["drift"]
    try:
        report = run_drift_check(reference_stats, current_df, drift_params)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
    print_report(report)

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = os.path.join(output_dir, f"drift_report_{timestamp}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {report_path}")

    if args.label:
        labeled_path = os.path.join(output_dir, f"drift_{args.label}.json")
        with open(labeled_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Stable copy written to {labeled_path}")

    raise SystemExit(1 if report["dataset_drift_detected"] else 0)


if __name__ == "__main__":
    main()
