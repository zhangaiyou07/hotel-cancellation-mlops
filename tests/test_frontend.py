from unittest.mock import Mock, patch

import requests

from frontend.app import app, format_factors

VALID_BOOKING = {
    "hotel": "City Hotel",
    "arrival_date": "2017-06-10",
    "lead_time": "120",
    "adr": "95.50",
    "deposit_type": "No Deposit",
    "market_segment": "Online TA",
}


def test_homepage():
    with app.test_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert b"Booking Cancellation Predictor" in response.data


def test_health():
    with app.test_client() as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json == {"status": "ok"}


def test_successful_prediction():
    mock_response = Mock()
    mock_response.json.return_value = {
        "booking_id": "test-001",
        "cancel_probability": 0.75,
        "risk_level": "high",
        "model_version": "1",
        "top_factors": [
            {
                "feature": "lead_time",
                "value": 120,
                "impact": 1.25,
            }
        ],
    }

    with patch(
        "frontend.app.requests.post",
        return_value=mock_response,
    ) as mock_post:
        with app.test_client() as client:
            response = client.post("/", data=VALID_BOOKING)

        assert response.status_code == 200
        assert b"75.0%" in response.data
        assert b"Days booked in advance" in response.data
        assert b"Increases risk" in response.data

        mock_post.assert_called_once()

        payload = mock_post.call_args.kwargs["json"]
        assert payload["lead_time"] == 120
        assert payload["adr"] == 95.50


def test_invalid_input():
    booking = {**VALID_BOOKING, "lead_time": "-1"}

    with patch("frontend.app.requests.post") as mock_post:
        with app.test_client() as client:
            response = client.post("/", data=booking)

        assert response.status_code == 200
        assert b"Lead time must be between 0 and 800 days." in response.data
        mock_post.assert_not_called()


def test_api_failure():
    with patch(
        "frontend.app.requests.post",
        side_effect=requests.exceptions.ConnectionError,
    ):
        with app.test_client() as client:
            response = client.post("/", data=VALID_BOOKING)

        assert response.status_code == 200
        assert b"The prediction service is currently unavailable." in response.data


def test_api_timeout():
    with patch(
        "frontend.app.requests.post",
        side_effect=requests.exceptions.Timeout,
    ):
        with app.test_client() as client:
            response = client.post("/", data=VALID_BOOKING)

        assert response.status_code == 200
        assert b"The prediction service timed out." in response.data


def test_shap_factor_formatting():
    factors = [
        {"feature": "lead_time", "value": 120, "impact": 0.5},
        {"feature": "deposit_type", "value": "No Deposit", "impact": -1.0},
    ]

    result = format_factors(factors)

    assert result[0]["feature"] == "deposit_type"
    assert result[0]["direction"] == "Decreases risk"
    assert result[0]["width"] == 100

    assert result[1]["direction"] == "Increases risk"
    assert result[1]["width"] == 50


def test_empty_shap_factors():
    assert format_factors([]) == []
