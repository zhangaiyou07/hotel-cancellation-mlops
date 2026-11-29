"""Traffic simulator: every test-set booking becomes a valid API request, injected drift really changes
the data, and true labels are stored only for bookings the API answered."""
import pandas as pd
import pytest
from sqlalchemy import select

from api.schemas import BookingRequest
from monitoring.bookings import inject_drift, load_test_set, row_to_request
from monitoring.db import get_engine, ground_truth
from monitoring.simulate_traffic import simulate


@pytest.fixture(scope="module")
def test_set(raw_df):
    return load_test_set(raw_df)


@pytest.fixture
def engine(prediction_store):
    return get_engine(str(prediction_store.engine.url))


def test_test_set_is_unseen_period(test_set):
    assert test_set["arrival_date"].min() >= pd.Timestamp("2017-05-01")


def test_every_test_booking_is_a_valid_request(test_set):
    for _, row in test_set.iterrows():
        request = row_to_request(row)
        assert "is_canceled" not in request  # the label must never reach the model
        BookingRequest(**request)  # raises if the API would reject it


def test_drifted_bookings_are_still_valid_requests(test_set):
    for _, row in inject_drift(test_set.head(2000)).iterrows():
        BookingRequest(**row_to_request(row))


def test_injected_drift_changes_the_distribution(test_set):
    drifted = inject_drift(test_set)
    assert drifted["lead_time"].mean() > 2 * test_set["lead_time"].mean()
    groups_before = (test_set["market_segment"] == "Groups").mean()
    groups_after = (drifted["market_segment"] == "Groups").mean()
    assert groups_after > groups_before + 0.3


def test_ground_truth_saved_only_for_answered_bookings(test_set, engine):
    statuses = iter([200, 422, 200])  # the second booking is rejected by the API
    sent = []

    def fake_send(payload):
        sent.append(payload)
        return next(statuses)

    counts = simulate(test_set.head(3), fake_send, engine, run_id="t")

    assert counts == {"sent": 3, "ok": 2, "failed": 1}
    assert [p["booking_id"] for p in sent] == ["t-0", "t-1", "t-2"]
    with engine.connect() as connection:
        saved = connection.execute(select(ground_truth.c.booking_id, ground_truth.c.is_canceled)).all()
    expected_labels = test_set.head(3)["is_canceled"].tolist()
    assert saved == [("t-0", expected_labels[0]), ("t-2", expected_labels[2])]
