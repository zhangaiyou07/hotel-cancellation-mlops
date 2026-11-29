"""Drift detection (Evidently): normal traffic is not flagged, injected drift is flagged and recommends
retraining, and a full run reads the logged predictions and writes one drift_metrics row."""
import pandas as pd
import pytest
from sqlalchemy import select

from monitoring.bookings import inject_drift, load_test_set, row_to_request, split_test_set
from monitoring.db import drift_metrics, get_engine, save_ground_truth
from monitoring.drift_job import (
    ALERT_SHARE,
    as_logged,
    evidently_drift,
    performance,
    run_once,
    should_retrain,
    to_feature_frame,
)


def as_frame(bookings: pd.DataFrame) -> pd.DataFrame:
    return to_feature_frame([as_logged(row_to_request(row)) for _, row in bookings.iterrows()])


@pytest.fixture(scope="module")
def halves(raw_df):
    return split_test_set(load_test_set(raw_df))


@pytest.fixture(scope="module")
def reference(halves):
    return as_frame(halves[0])


@pytest.fixture
def engine(prediction_store):
    return get_engine(str(prediction_store.engine.url))


def test_reference_and_live_traffic_do_not_overlap(halves):
    reference, live = halves
    assert len(reference) > 1000 and len(live) > 1000
    assert abs(len(reference) - len(live)) <= 1


def test_normal_traffic_is_not_flagged(reference, halves):
    current = as_frame(halves[1].sample(300, random_state=1))
    metrics = evidently_drift(reference, current)
    assert metrics["share_drifted_columns"] < ALERT_SHARE
    assert not should_retrain(metrics)
    assert not metrics["dataset_drift"]


def test_injected_drift_is_flagged_and_triggers_retraining(reference, halves):
    current = as_frame(inject_drift(halves[1].sample(300, random_state=1)))
    metrics = evidently_drift(reference, current)
    assert metrics["share_drifted_columns"] > ALERT_SHARE
    assert {"lead_time", "market_segment"} <= set(metrics["drifted_columns"])
    assert should_retrain(metrics)
    assert metrics["dataset_drift"]


def test_performance_needs_both_classes():
    one_class = pd.DataFrame({"cancel_probability": [0.2, 0.9], "is_canceled": [1, 1]})
    assert performance(one_class) == {"n_labeled": 2, "roc_auc": None, "pr_auc": None}

    window = pd.DataFrame({"cancel_probability": [0.1, 0.9, 0.5], "is_canceled": [0, 1, None]})
    result = performance(window)
    assert result["n_labeled"] == 2
    assert result["roc_auc"] == 1.0


def test_run_once_writes_drift_metrics(engine, prediction_store, reference, halves):
    bookings = halves[1].head(40)
    for i, (_, row) in enumerate(bookings.iterrows()):
        probability = 0.9 if row["is_canceled"] else 0.1
        prediction_store.save(f"b-{i}", as_logged(row_to_request(row)), probability, "low", "1")
        save_ground_truth(engine, f"b-{i}", int(row["is_canceled"]))

    metrics = run_once(engine, reference, window_minutes=5)

    assert metrics is not None
    with engine.connect() as connection:
        row = connection.execute(select(drift_metrics)).mappings().one()
    assert row["n_predictions"] == 40
    assert row["n_labeled"] == 40
    assert row["roc_auc"] == 1.0  # the fake predictions above are perfect
    assert 0 <= row["share_drifted_columns"] <= 1


def test_run_once_skips_too_few_predictions(engine, prediction_store, reference, halves):
    row = halves[1].iloc[0]
    prediction_store.save("only-one", as_logged(row_to_request(row)), 0.5, "medium", "1")

    assert run_once(engine, reference, window_minutes=5) is None
    with engine.connect() as connection:
        assert connection.execute(select(drift_metrics)).all() == []
