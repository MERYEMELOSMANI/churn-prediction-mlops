import csv
import logging

from churn.api.schemas import CustomerFeatures
from churn.config import PREDICTIONS_LOG_PATH

logger = logging.getLogger(__name__)


def log_prediction_input(features: CustomerFeatures) -> None:
    """Append a request's raw features to the predictions log for later drift checks.

    Never lets a logging failure break the actual prediction response.
    """
    try:
        PREDICTIONS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        row = features.model_dump()
        file_exists = PREDICTIONS_LOG_PATH.exists()
        with open(PREDICTIONS_LOG_PATH, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        logger.exception("Failed to log prediction input; continuing without logging.")
