"""Turns rows of the hotel dataset into API requests, and injects drift.

Shared by the traffic simulator (what we send) and, later, the drift job (the training reference
must be described with exactly the same fields as the live requests).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from api.schemas import BookingRequest
from src.features import TARGET, basic_clean, load_raw, temporal_split

# Fields the API accepts, in the order of the request schema (booking_id is added separately)
REQUEST_FIELDS = [name for name in BookingRequest.model_fields if name != "booking_id"]
INT_FIELDS = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
]
OPTIONAL_ID_FIELDS = ["agent", "company"]  # missing in the data means "no agent / no company"


def load_test_set(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """The out-of-time test set (arrivals from May 2017): data the model has never seen."""
    raw = load_raw() if raw is None else raw
    _, test = temporal_split(basic_clean(raw))
    return test.dropna(subset=["market_segment"]).reset_index(drop=True)  # required by the API


def load_reference_set(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """The training period, used by the drift job as the 'normal' distribution."""
    raw = load_raw() if raw is None else raw
    train, _ = temporal_split(basic_clean(raw))
    return train.dropna(subset=["market_segment"]).reset_index(drop=True)


def row_to_request(row: pd.Series) -> dict:
    """One dataset row -> the JSON body of POST /predict. The true outcome is never sent."""
    request = {}
    for field in REQUEST_FIELDS:
        value = row.get(field)
        if field in OPTIONAL_ID_FIELDS:
            request[field] = None if pd.isna(value) else int(value)
        elif pd.isna(value):
            continue  # missing optional value -> let the API use its default
        elif field == "arrival_date":
            request[field] = pd.Timestamp(value).date().isoformat()
        elif field in INT_FIELDS:
            request[field] = int(value)
        elif field == "adr":
            request[field] = round(float(value), 2)
        else:
            request[field] = value
    return request


def inject_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Simulate a change in the booking population, e.g. a big group-travel promotion booked far ahead:
    - bookings are made much earlier (lead_time x3)
    - prices go up (adr x1.6)
    - 60% of bookings come from the Groups segment, 30% have a non-refundable deposit
    Values are clipped to the ranges the API accepts, so drifted bookings are still valid requests."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    drifted["lead_time"] = (drifted["lead_time"] * 3).clip(upper=800)
    drifted["adr"] = (drifted["adr"] * 1.6).clip(upper=999)
    drifted.loc[rng.random(len(drifted)) < 0.6, "market_segment"] = "Groups"
    drifted.loc[rng.random(len(drifted)) < 0.3, "deposit_type"] = "Non Refund"
    return drifted


def true_label(row: pd.Series) -> int:
    return int(row[TARGET])
