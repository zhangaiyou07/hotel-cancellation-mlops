# Image of the monitoring service (Evidently drift job; also contains the traffic simulator).
# Build from the repository root (it needs src/, api/, monitoring/ and the dataset):
#   docker build -f monitoring/Dockerfile -t hotel-monitoring .
FROM python:3.11-slim

# XGBoost (pulled in by requirements.txt) needs the OpenMP library
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
COPY monitoring/requirements.txt monitoring/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -r monitoring/requirements.txt

# The dataset is needed for the reference data (the half of the test period the simulator never sends)
COPY data/hotel_bookings.csv data/hotel_bookings.csv
COPY src/ src/
COPY api/ api/
COPY monitoring/ monitoring/
RUN chmod -R a+rX /app

RUN useradd --create-home appuser
USER appuser

ENV PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    DATABASE_URL=sqlite:////tmp/predictions.db

CMD ["python", "-m", "monitoring.drift_job"]
