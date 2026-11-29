"""Tables owned by the monitoring service. They live in the same `mlops` database as the API's
`predictions` table (see api/store.py), so everything can be joined on booking_id.

- ground_truth:  the true outcome of each booking, written by the traffic simulator. In real life the
                 label only arrives at check-in (label delay), so it is stored separately from the
                 prediction and joined later.
- drift_metrics: one row per run of the Evidently drift job. Grafana reads this table for the drift
                 panels and the drift alert.
"""
import os
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
)
from sqlalchemy.engine import Engine

# Same variable as the API. In docker-compose:
# DATABASE_URL=postgresql+psycopg://user:password@postgres:5432/mlops
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///predictions.db")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


metadata = MetaData()

ground_truth = Table(
    "ground_truth",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("booking_id", String(64), nullable=False, index=True),  # same id the API stores
    Column("is_canceled", Integer, nullable=False),  # 1 = cancelled, 0 = not cancelled
    Column("recorded_at", DateTime(timezone=True), nullable=False, default=_utc_now),
)

drift_metrics = Table(
    "drift_metrics",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("computed_at", DateTime(timezone=True), nullable=False, default=_utc_now, index=True),
    # the time window of predictions that this run looked at
    Column("window_start", DateTime(timezone=True), nullable=False),
    Column("window_end", DateTime(timezone=True), nullable=False),
    Column("n_predictions", Integer, nullable=False),
    # --- data drift (Evidently, current window vs. training reference)
    Column("n_drifted_columns", Integer, nullable=False),
    Column("share_drifted_columns", Float, nullable=False),  # 0..1, used by the Grafana alert
    Column("dataset_drift", Boolean, nullable=False),
    Column("drifted_columns", JSON, nullable=False),  # list of feature names, e.g. ["lead_time"]
    # --- prediction drift
    Column("mean_cancel_probability", Float, nullable=True),
    # --- model performance: only when true labels are available for the window
    Column("n_labeled", Integer, nullable=False, default=0),
    Column("roc_auc", Float, nullable=True),
    Column("pr_auc", Float, nullable=True),
)


def get_engine(url: str = DATABASE_URL) -> Engine:
    """Connect to the database and create the monitoring tables if they do not exist yet."""
    engine = create_engine(url)
    metadata.create_all(engine)
    return engine


def save_ground_truth(engine: Engine, booking_id: str, is_canceled: int) -> None:
    """Store the true outcome of one booking."""
    if is_canceled not in (0, 1):
        raise ValueError(f"is_canceled must be 0 or 1, got {is_canceled!r}")
    with engine.begin() as connection:
        connection.execute(ground_truth.insert().values(booking_id=booking_id, is_canceled=int(is_canceled)))


def save_drift_metrics(engine: Engine, metrics: dict) -> None:
    """Store the result of one drift-job run (one row in drift_metrics)."""
    if not 0 <= metrics["share_drifted_columns"] <= 1:
        raise ValueError("share_drifted_columns must be between 0 and 1")
    with engine.begin() as connection:
        connection.execute(drift_metrics.insert().values(**metrics))
