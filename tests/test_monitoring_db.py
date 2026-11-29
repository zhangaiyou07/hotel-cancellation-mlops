"""Monitoring tables: they are created automatically, have the columns Grafana relies on, and
ground truth can be joined with the API's predictions on booking_id."""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect, select

from api.store import predictions
from monitoring.db import drift_metrics, get_engine, ground_truth, save_drift_metrics, save_ground_truth


@pytest.fixture
def engine(prediction_store):
    """Monitoring tables in the same throw-away SQLite file as the test prediction store."""
    return get_engine(str(prediction_store.engine.url))


def drift_row(**overrides) -> dict:
    end = datetime.now(timezone.utc)
    row = {
        "window_start": end - timedelta(minutes=5),
        "window_end": end,
        "n_predictions": 200,
        "n_drifted_columns": 2,
        "share_drifted_columns": 0.1,
        "dataset_drift": False,
        "drifted_columns": ["lead_time", "adr"],
        "mean_cancel_probability": 0.37,
    }
    return row | overrides


def test_tables_are_created(engine):
    tables = inspect(engine).get_table_names()
    assert {"predictions", "ground_truth", "drift_metrics"} <= set(tables)


def test_drift_metrics_has_columns_used_by_grafana(engine):
    columns = {c["name"] for c in inspect(engine).get_columns("drift_metrics")}
    assert {"computed_at", "share_drifted_columns", "dataset_drift", "roc_auc", "pr_auc"} <= columns


def test_ground_truth_joins_with_predictions(engine, prediction_store):
    prediction_store.save("b-1", {"lead_time": 10}, 0.8, "high", "test")
    save_ground_truth(engine, "b-1", 1)

    query = select(predictions.c.cancel_probability, ground_truth.c.is_canceled).join(
        ground_truth, predictions.c.booking_id == ground_truth.c.booking_id
    )
    with engine.connect() as connection:
        rows = connection.execute(query).all()

    assert rows == [(0.8, 1)]


def test_invalid_label_is_rejected(engine):
    with pytest.raises(ValueError):
        save_ground_truth(engine, "b-2", 2)


def test_drift_metrics_saved_without_labels(engine):
    save_drift_metrics(engine, drift_row())  # no ground truth yet -> no roc_auc

    with engine.connect() as connection:
        row = connection.execute(select(drift_metrics)).mappings().one()

    assert row["share_drifted_columns"] == 0.1
    assert row["drifted_columns"] == ["lead_time", "adr"]
    assert row["roc_auc"] is None
    assert row["n_labeled"] == 0
    assert row["computed_at"] is not None


def test_share_out_of_range_is_rejected(engine):
    with pytest.raises(ValueError):
        save_drift_metrics(engine, drift_row(share_drifted_columns=1.5))
