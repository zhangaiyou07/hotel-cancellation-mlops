"""Exercise the real frontend and prediction API over HTTP."""
import os
import re

import httpx
import pytest

FRONTEND_URL = os.getenv("FRONTEND_URL")
API_URL = os.getenv("API_URL")
pytestmark = pytest.mark.skipif(
    not FRONTEND_URL or not API_URL,
    reason="set FRONTEND_URL and API_URL to test running containers",
)

BOOKING = {
    "hotel": "City Hotel",
    "arrival_date": "2017-06-10",
    "lead_time": 120,
    "adr": 95.50,
    "deposit_type": "No Deposit",
    "market_segment": "Online TA",
}


@pytest.fixture(scope="module")
def frontend():
    with httpx.Client(base_url=FRONTEND_URL, timeout=60) as client:
        yield client


def test_frontend_health(frontend):
    response = frontend.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_frontend_homepage(frontend):
    response = frontend.get("/")
    assert response.status_code == 200
    assert "Booking Cancellation Predictor" in response.text
    assert "View default booking assumptions" in response.text
    assert "Portugal (PRT)" in response.text
    assert "No Prediction Yet" in response.text


def test_real_prediction(frontend):
    # Warm the model and obtain the expected result without fixing a probability.
    response = httpx.post(f"{API_URL.rstrip('/')}/predict", json=BOOKING, timeout=60)
    assert response.status_code == 200, response.text
    expected = response.json()
    assert expected["top_factors"], "the champion model should be explainable"

    page = frontend.post("/", data=BOOKING)
    assert page.status_code == 200, page.text
    probability = re.search(r'class="circle-content">\s*<strong>\s*([\d.]+)%', page.text)
    assert probability is not None, "prediction probability is missing"
    assert float(probability.group(1)) == pytest.approx(
        expected["cancel_probability"] * 100, abs=0.051
    )
    assert f'{expected["risk_level"].capitalize()} Cancellation Risk' in page.text
    assert "Why This Prediction?" in page.text
    assert page.text.count('class="factor"') == min(5, len(expected["top_factors"]))
    assert "No Prediction Yet" not in page.text


def test_invalid_booking(frontend):
    response = frontend.post("/", data={**BOOKING, "lead_time": -1})
    assert response.status_code == 200
    assert "Lead time must be between 0 and 800 days." in response.text
    assert "No Prediction Yet" in response.text
