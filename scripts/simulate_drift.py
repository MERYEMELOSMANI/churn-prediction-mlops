"""Demo helper: perturbs a copy of the test set to simulate real-world drift,
so the drift CLI can be shown flagging a clean baseline vs. a drifted batch.

Usage:
    python scripts/simulate_drift.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.config import DATA_PROCESSED_DIR, TEST_DATA_PATH  # noqa: E402

OUTPUT_PATH = DATA_PROCESSED_DIR / "test_drifted.csv"


def simulate_drift(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Simulates a plausible real-world shift: a fiber/streaming push bundled with a
    price increase, changing the mix of several correlated features at once - not
    just an isolated one-off column tweak.
    """
    rng = np.random.default_rng(random_state)
    drifted = df.copy()

    # Shift monthly charges up (e.g. a pricing change) and tenure down (a wave of new signups).
    drifted["MonthlyCharges"] = drifted["MonthlyCharges"] * 1.4
    drifted["tenure"] = (drifted["tenure"] * 0.4).round().astype(int)

    # Skew contract distribution heavily toward month-to-month (e.g. a promo campaign).
    flip_mask = rng.random(len(drifted)) < 0.6
    drifted.loc[flip_mask, "Contract"] = "Month-to-month"

    # Inject a payment method value unseen at training time.
    unseen_mask = rng.random(len(drifted)) < 0.1
    drifted.loc[unseen_mask, "PaymentMethod"] = "Crypto"

    # A fiber/streaming bundle push: more fiber customers, more streaming add-ons.
    fiber_mask = rng.random(len(drifted)) < 0.5
    drifted.loc[fiber_mask, "InternetService"] = "Fiber optic"
    streaming_mask = rng.random(len(drifted)) < 0.5
    drifted.loc[streaming_mask, "StreamingTV"] = "Yes"
    drifted.loc[streaming_mask, "StreamingMovies"] = "Yes"

    # Paperless billing push (e.g. a sustainability campaign).
    paperless_mask = rng.random(len(drifted)) < 0.5
    drifted.loc[paperless_mask, "PaperlessBilling"] = "Yes"

    return drifted


def main() -> None:
    df = pd.read_csv(TEST_DATA_PATH)
    drifted = simulate_drift(df)
    drifted.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(drifted)} synthetically-drifted rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
