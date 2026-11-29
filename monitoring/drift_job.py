"""Evidently drift job: every DRIFT_INTERVAL_SECONDS, look at the predictions of the last
DRIFT_WINDOW_MINUTES, compare their input features with the reference data using Evidently, compute
model performance where true labels exist, and write one row to the drift_metrics table (read by Grafana).

    python -m monitoring.drift_job            # run forever (what the docker-compose service does)
    python -m monitoring.drift_job --once     # one run, then exit

Settings: DATABASE_URL, DRIFT_INTERVAL_SECONDS (default 60), DRIFT_WINDOW_MINUTES (default 5),
DRIFT_ALERT_SHARE (default 0.3, same threshold as the Grafana alert).
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import select
from sqlalchemy.engine import Engine

from api.schemas import BookingRequest
from api.store import predictions
from monitoring.bookings import load_test_set, row_to_request, split_test_set
from monitoring.db import DATABASE_URL, get_engine, ground_truth, save_drift_metrics

logger = logging.getLogger("drift_job")

# Features checked for drift. arrival_date is left out (it changes by definition), and so are the
# agent / company ids (identifiers, mostly empty).
NUMERICAL = [
    "lead_time",
    "adr",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
]
CATEGORICAL = [
    "hotel",
    "deposit_type",
    "market_segment",
    "meal",
    "country",
    "distribution_channel",
    "customer_type",
    "reserved_room_type",
    "is_repeated_guest",
]
FEATURES = NUMERICAL + CATEGORICAL

MIN_PREDICTIONS = int(os.getenv("DRIFT_MIN_PREDICTIONS", "30"))  # fewer rows -> drift tests are not reliable
ALERT_SHARE = float(os.getenv("DRIFT_ALERT_SHARE", "0.3"))


def to_feature_frame(records: list[dict]) -> pd.DataFrame:
    """API requests (or the `features` JSON logged by the API) -> one column per monitored feature."""
    frame = pd.DataFrame.from_records(records).reindex(columns=FEATURES)
    frame[NUMERICAL] = frame[NUMERICAL].apply(pd.to_numeric, errors="coerce").astype(float)
    frame[CATEGORICAL] = frame[CATEGORICAL].astype(str).astype(object)
    return frame


def load_reference() -> pd.DataFrame:
    """Reference = the half of the out-of-time test period that the simulator never sends, encoded exactly
    like the API logs its input (same defaults for missing values)."""
    reference, _ = split_test_set(load_test_set())
    return to_feature_frame([as_logged(row_to_request(row)) for _, row in reference.iterrows()])


def as_logged(request: dict) -> dict:
    """What the API stores in predictions.features for this request (see api/main.py)."""
    return BookingRequest(**request).model_dump(mode="json", exclude={"booking_id"})


def read_window(engine: Engine, start: datetime, end: datetime) -> pd.DataFrame:
    """Predictions made in [start, end), with their true label when the simulator logged one."""
    query = (
        select(predictions.c.cancel_probability, predictions.c.features, ground_truth.c.is_canceled)
        .outerjoin(ground_truth, predictions.c.booking_id == ground_truth.c.booking_id)
        .where(predictions.c.created_at >= start, predictions.c.created_at < end)
    )
    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()
    if not rows:
        return pd.DataFrame(columns=[*FEATURES, "cancel_probability", "is_canceled"])
    window = to_feature_frame([row["features"] for row in rows])
    window["cancel_probability"] = [row["cancel_probability"] for row in rows]
    window["is_canceled"] = [row["is_canceled"] for row in rows]
    return window


def evidently_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Run Evidently's data-drift test on every monitored feature (current window vs. reference)."""
    try:  # Evidently >= 0.7 keeps this report API under evidently.legacy
        from evidently.legacy.metrics import DataDriftTable
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report
    except ImportError:  # Evidently 0.4 - 0.6
        from evidently.metrics import DataDriftTable
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report

    mapping = ColumnMapping(
        target=None, prediction=None, numerical_features=NUMERICAL, categorical_features=CATEGORICAL
    )
    report = Report(metrics=[DataDriftTable()])
    report.run(reference_data=reference[FEATURES], current_data=current[FEATURES], column_mapping=mapping)
    by_column = report.as_dict()["metrics"][0]["result"]["drift_by_columns"]

    drifted = sorted(column for column, result in by_column.items() if result["drift_detected"])
    share = len(drifted) / len(by_column)
    return {
        "n_drifted_columns": len(drifted),
        "share_drifted_columns": share,
        # same threshold as the Grafana alert (Evidently's default of 50% would hide the injected drift)
        "dataset_drift": share > ALERT_SHARE,
        "drifted_columns": drifted,
    }


def performance(window: pd.DataFrame) -> dict:
    """ROC-AUC and PR-AUC on the predictions whose true outcome is known (needs both classes)."""
    labeled = window.dropna(subset=["is_canceled"])
    result = {"n_labeled": len(labeled), "roc_auc": None, "pr_auc": None}
    if labeled["is_canceled"].nunique() == 2:
        y_true = labeled["is_canceled"].astype(int)
        result["roc_auc"] = float(roc_auc_score(y_true, labeled["cancel_probability"]))
        result["pr_auc"] = float(average_precision_score(y_true, labeled["cancel_probability"]))
    return result


def should_retrain(metrics: dict, threshold: float = ALERT_SHARE) -> bool:
    """Same rule as the Grafana alert: too large a share of the features has drifted."""
    return metrics["share_drifted_columns"] > threshold


def run_once(
    engine: Engine, reference: pd.DataFrame, window_minutes: float, now: datetime | None = None
) -> dict | None:
    """Check the last `window_minutes` of predictions and store the result. None if too few predictions."""
    end = now or datetime.now(timezone.utc)
    start = end - timedelta(minutes=window_minutes)
    window = read_window(engine, start, end)
    if len(window) < MIN_PREDICTIONS:
        logger.info("only %d predictions in the last %s min, skipping", len(window), window_minutes)
        return None

    metrics = {
        "window_start": start,
        "window_end": end,
        "n_predictions": len(window),
        **evidently_drift(reference, window),
        "mean_cancel_probability": float(window["cancel_probability"].mean()),
        **performance(window),
    }
    save_drift_metrics(engine, metrics)
    logger.info(
        "%d predictions, drifted share %.2f %s, roc_auc %s",
        metrics["n_predictions"],
        metrics["share_drifted_columns"],
        metrics["drifted_columns"],
        metrics["roc_auc"],
    )
    if should_retrain(metrics):
        logger.warning("DRIFT ALERT: drifted share above %.2f -> retraining recommended", ALERT_SHARE)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--once", action="store_true", help="run one check and exit")
    parser.add_argument("--interval", type=float, default=float(os.getenv("DRIFT_INTERVAL_SECONDS", "60")))
    parser.add_argument("--window", type=float, default=float(os.getenv("DRIFT_WINDOW_MINUTES", "5")))
    parser.add_argument("--database-url", default=DATABASE_URL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    engine = get_engine(args.database_url)
    predictions.create(engine, checkfirst=True)  # normally created by the API, which may not be up yet
    reference = load_reference()
    logger.info("reference: %d rows; window %s min, every %ss", len(reference), args.window, args.interval)
    while True:
        try:
            run_once(engine, reference, args.window)
        except Exception:  # keep the service alive; the error is visible in `docker compose logs monitoring`
            logger.exception("drift check failed")
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
