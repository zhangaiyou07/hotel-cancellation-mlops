"""Turns rows of the hotel dataset into API requests, splits the test period into reference and live
traffic, and injects drift. Shared by the traffic simulator and the drift job, so the reference is
described with exactly the same fields as the live requests.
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


def split_test_set(test: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the test period into two random halves with the same distribution:
    - reference: what "normal" traffic looks like, used by the drift job
    - live: the bookings the simulator replays as production traffic
    Why not the training data as reference? 2015 - Apr 2017 already differs from May - Aug 2017 in
    about half of the features (summer season, growth of online bookings), so it would flag drift
    all the time. The reference should describe the period the champion model was validated on."""
    shuffled = test.sample(frac=1, random_state=seed).reset_index(drop=True)
    half = len(shuffled) // 2
    return shuffled.iloc[:half].reset_index(drop=True), shuffled.iloc[half:].reset_index(drop=True)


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
    """Simulate a change in the booking population: a big group-travel promotion booked far ahead.
    - bookings are made much earlier (lead_time x3) and prices go up (adr x1.6)
    - bigger parties (+1 adult) staying longer (+2 week nights)
    - 60% Groups segment, 50% Transient-Party customers, 50% through travel agents (TA/TO),
      30% non-refundable deposits
    Values are clipped to the ranges the API accepts, so drifted bookings are still valid requests."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    n = len(drifted)
    drifted["lead_time"] = (drifted["lead_time"] * 3).clip(upper=800)
    drifted["adr"] = (drifted["adr"] * 1.6).clip(upper=999)
    drifted["adults"] = (drifted["adults"] + 1).clip(upper=60)
    drifted["stays_in_week_nights"] = (drifted["stays_in_week_nights"] + 2).clip(upper=60)
    drifted.loc[rng.random(n) < 0.6, "market_segment"] = "Groups"
    drifted.loc[rng.random(n) < 0.5, "customer_type"] = "Transient-Party"
    drifted.loc[rng.random(n) < 0.5, "distribution_channel"] = "TA/TO"
    drifted.loc[rng.random(n) < 0.3, "deposit_type"] = "Non Refund"
    return drifted


def true_label(row: pd.Series) -> int:
    return int(row[TARGET])
