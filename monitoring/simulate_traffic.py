"""Traffic simulator: sends unseen bookings to the model API, one request at a time, and stores each
booking's true outcome in the ground_truth table so the drift job can later compute model performance.
The bookings come from the "live" half of the out-of-time test set; the other half is the drift job's
reference.

Examples (stack running with `docker compose up`):
    python -m monitoring.simulate_traffic --n 300 --rps 5            # normal traffic
    python -m monitoring.simulate_traffic --n 300 --rps 5 --drift    # traffic with injected drift

Settings: API_URL (default http://localhost:8000) and DATABASE_URL (the `mlops` Postgres database).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy.engine import Engine

from monitoring.bookings import inject_drift, load_test_set, row_to_request, split_test_set, true_label
from monitoring.db import DATABASE_URL, get_engine, save_ground_truth

logger = logging.getLogger("simulator")

# (payload) -> HTTP status code. Replaced by a fake in the tests, so they need no running API.
Sender = Callable[[dict], int]


def http_sender(api_url: str, timeout: float = 30) -> Sender:
    """POST each booking to {api_url}/predict and return the HTTP status (0 if the API is unreachable)."""

    def send(payload: dict) -> int:
        request = urllib.request.Request(
            f"{api_url.rstrip('/')}/predict",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status
        except urllib.error.HTTPError as error:  # 422 invalid input, 503 model not loaded, ...
            return error.code
        except (urllib.error.URLError, TimeoutError):
            return 0

    return send


def simulate(
    bookings: pd.DataFrame, send: Sender, engine: Engine, run_id: str, rps: float = 0
) -> dict[str, int]:
    """Send every booking to the API; save the true label only for bookings the API answered."""
    counts = {"sent": 0, "ok": 0, "failed": 0}
    for i, (_, row) in enumerate(bookings.iterrows()):
        booking_id = f"{run_id}-{i}"
        status = send({"booking_id": booking_id, **row_to_request(row)})
        counts["sent"] += 1
        if status == 200:
            save_ground_truth(engine, booking_id, true_label(row))
            counts["ok"] += 1
        else:
            counts["failed"] += 1
            logger.warning("booking %s: API returned status %s", booking_id, status)
        if counts["sent"] % 50 == 0:
            logger.info("%s", counts)
        if rps > 0:
            time.sleep(1 / rps)
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--n", type=int, default=300, help="number of bookings to send (default 300)")
    parser.add_argument("--rps", type=float, default=5, help="requests per second, 0 = as fast as possible")
    parser.add_argument("--drift", action="store_true", help="inject drift into the bookings")
    parser.add_argument("--seed", type=int, default=42, help="random seed for sampling and drift")
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--database-url", default=DATABASE_URL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    _, live = split_test_set(load_test_set())
    bookings = live.sample(n=args.n, random_state=args.seed)
    if args.drift:
        bookings = inject_drift(bookings, seed=args.seed)
    run_id = ("drift-" if args.drift else "normal-") + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    logger.info("run %s: sending %d bookings to %s", run_id, len(bookings), args.api_url)
    counts = simulate(bookings, http_sender(args.api_url), get_engine(args.database_url), run_id, args.rps)
    logger.info("done: %s", counts)


if __name__ == "__main__":
    main()
