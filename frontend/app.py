import os
from datetime import date

import requests
from flask import Flask, render_template, request

app = Flask(__name__)

API_URL = os.getenv("API_URL", "http://localhost:8000")

HOTEL_TYPES = ["City Hotel", "Resort Hotel"]

DEPOSIT_TYPES = ["No Deposit", "Non Refund", "Refundable"]

MARKET_SEGMENTS = [
    "Online TA",
    "Offline TA/TO",
    "Groups",
    "Direct",
    "Corporate",
    "Complementary",
    "Aviation",
]

FEATURE_LABELS = {
    "hotel": "Hotel type",
    "lead_time": "Days booked in advance",
    "log_lead_time": "Days booked in advance (log scale)",
    "adr": "Average daily rate",
    "deposit_type": "Deposit type",
    "market_segment": "Market segment",
    "total_nights": "Total nights",
    "prev_cancel_ratio": "Previous cancellation ratio",
    "previous_cancellations": "Previous cancellations",
    "customer_type": "Customer type",
    "is_repeated_guest": "Repeated guest",
    "total_guests": "Total guests",
    "arrival_dow": "Arrival day of week",
    "booking_dow": "Booking day of week",
    "country": "Country",
    "distribution_channel": "Distribution channel",
    "reserved_room_type": "Reserved room type",
    "days_in_waiting_list": "Days in waiting list",
}


def validate_booking(form):
    hotel = form.get("hotel", "")
    arrival_date = form.get("arrival_date", "")
    deposit_type = form.get("deposit_type", "")
    market_segment = form.get("market_segment", "")

    if hotel not in HOTEL_TYPES:
        raise ValueError("Please select a valid hotel type.")

    try:
        arrival_date = date.fromisoformat(arrival_date).isoformat()
    except ValueError:
        raise ValueError("Please enter a valid arrival date.") from None

    try:
        lead_time = int(form.get("lead_time", ""))
    except ValueError:
        raise ValueError("Lead time must be a whole number.") from None

    if not 0 <= lead_time <= 800:
        raise ValueError("Lead time must be between 0 and 800 days.")

    try:
        adr = float(form.get("adr", ""))
    except ValueError:
        raise ValueError("Please enter a valid daily rate.") from None

    if not 0 <= adr < 1000:
        raise ValueError("Daily rate must be between 0 and 1000 EUR (exclusive).")

    if deposit_type not in DEPOSIT_TYPES:
        raise ValueError("Please select a valid deposit type.")

    if market_segment not in MARKET_SEGMENTS:
        raise ValueError("Please select a valid market segment.")

    return {
        "hotel": hotel,
        "arrival_date": arrival_date,
        "lead_time": lead_time,
        "adr": adr,
        "deposit_type": deposit_type,
        "market_segment": market_segment,
    }


def format_factors(factors):
    factors = sorted(
        factors,
        key=lambda factor: abs(factor["impact"]),
        reverse=True,
    )[:5]

    max_impact = max(
        (abs(factor["impact"]) for factor in factors),
        default=0,
    )

    formatted = []

    for factor in factors:
        feature = factor["feature"]
        impact = factor["impact"]

        if impact > 0:
            direction = "Increases risk"
        elif impact < 0:
            direction = "Decreases risk"
        else:
            direction = "Neutral"

        formatted.append({
            "feature": feature,
            "label": FEATURE_LABELS.get(
                feature,
                feature.replace("_", " ").title(),
            ),
            "value": factor.get("value"),
            "impact": impact,
            "direction": direction,
            "width": (
                abs(impact) / max_impact * 100
                if max_impact > 0 else 0
            ),
        })

    return formatted


@app.route("/health")
def health():
    return {"status": "ok"}


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    form_data = {
        "hotel": "City Hotel",
        "arrival_date": date.today().isoformat(),
        "lead_time": "120",
        "adr": "95.50",
        "deposit_type": "No Deposit",
        "market_segment": "Online TA",
    }

    if request.method == "POST":
        form_data.update(request.form.to_dict())

        try:
            booking = validate_booking(form_data)
        except ValueError as exc:
            error = str(exc)
        else:
            try:
                response = requests.post(
                    f"{API_URL.rstrip('/')}/predict",
                    json=booking,
                    timeout=15,
                )

                response.raise_for_status()
                data = response.json()

                probability = float(data["cancel_probability"])
                risk_level = data["risk_level"]

                if not 0 <= probability <= 1:
                    raise ValueError("Invalid probability.")

                if risk_level not in ("low", "medium", "high"):
                    raise ValueError("Invalid risk level.")

                result = {
                    "probability": probability * 100,
                    "risk_level": risk_level,
                    "booking_id": data.get("booking_id"),
                    "model_version": data.get("model_version"),
                    "top_factors": format_factors(
                        data.get("top_factors", [])
                    ),
                }

            except requests.exceptions.Timeout:
                error = "The prediction service timed out. Please try again."

            except requests.exceptions.RequestException:
                error = (
                    "The prediction service is currently unavailable. "
                    "Please try again later."
                )

            except (ValueError, KeyError, TypeError, AttributeError):
                error = "The prediction service returned an invalid response."

    return render_template(
        "index.html",
        form_data=form_data,
        hotel_types=HOTEL_TYPES,
        deposit_types=DEPOSIT_TYPES,
        market_segments=MARKET_SEGMENTS,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501)
