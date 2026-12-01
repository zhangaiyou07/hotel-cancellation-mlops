# 🏨 Hotel Booking Cancellation — End-to-End MLOps

INSY 684 group project (McGill MMA, Fall 2026). We take the hotel-cancellation model we built in INSY 674
([original repo](https://github.com/zhangaiyou07/hotel-cancellation-prediction)) and turn it into a
production-style ML system: orchestrated training, experiment tracking, a model registry, a containerized
API + frontend, and monitoring for drift.

**Team:** Group 8

| Member | GitHub | What they built | PRs (feature branches) |
|---|---|---|---|
| Zijia Zhang | [@zhangaiyou07](https://github.com/zhangaiyou07) | Repo setup, CI, branch protection, MLflow training script; docker-compose stack (Postgres, MLflow server, Prometheus, Grafana, API integration); CD to GHCR; Grafana API and drift dashboards + drift alert and retraining webhook (as code); README | #1, #2, #9, #10, #13, #16, #20, #24, #25, #26, #29 (`feature/dashboards-cicd`, `feat/cd-ghcr`, `feat/compose-api`, `feat/grafana-api-dashboard`, `feat/grafana-drift-alert`, `feat/grafana-retrain-webhook`, `docs/…`) |
| Zexi Liu | [@zexisui](https://github.com/zexisui) | Prefect training flow, training container, one-command startup (API waits for a champion), retrainer service (drift alert → automatic retraining) + tests | #6, #22, #27 (`feature/training-pipeline`, `feat/prefect-flow`, `feat/automatic-retraining`) |
| Cassie Yang | [@cass1eoo](https://github.com/cass1eoo) | Monitoring tables (`ground_truth`, `drift_metrics`), traffic simulator with drift injection, Evidently drift job and monitoring service | #4, #17, #18, #19 (`feature/monitoring`, `feature/monitoring-tables`, `feature/traffic-simulator`, `feature/drift-job`) |
| Mo Zhou | [@MoZhou-vicky](https://github.com/MoZhou-vicky) | Model API (FastAPI): input validation, loading the `@champion` model, `/metrics`, logging predictions to Postgres, Dockerfile + integration test, SHAP top factors | #3, #7, #8, #11, #12, #14, #15 (`feature/model-api`, `feature/api-*`: skeleton, load-model, metrics, prediction-log, docker, top-factors) |
| Siyu Liu | [@Siyu-Liu123](https://github.com/Siyu-Liu123) | Flask frontend (form, risk display, SHAP reasons, error handling), its container and CD image, default-assumptions panel, frontend container integration tests; presentation | #5, #23, #28 (`feature/frontend`, `feat/frontend-polish`) |

Every PR was reviewed and approved by another member before merging (merge commits, no squash).

---

## Problem

37% of bookings in the [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
dataset (119,390 bookings, two Portuguese hotels) are cancelled, and every cancellation that is not re-sold
is an empty room. When a booking is **created**, the model predicts the probability that it will be
cancelled, using only information available at that moment. The revenue-management team uses the score to
set overbooking levels and to contact high-risk guests early.

- **Task:** binary classification, target `is_canceled`
- **Main metric:** ROC-AUC on an out-of-time test set (train: arrivals before May 2017, test: May–Aug 2017)
- **Baseline:** today's rule of thumb, the historical cancellation rate of the booking's
  hotel × market segment × deposit type (ROC-AUC ≈ 0.69)

---

## Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training · Prefect flow (training service)"]
        DATA[("data/hotel_bookings.csv")] --> FE_ENG["Clean + feature engineering<br/>src/features.py"]
        FE_ENG --> FIT["Train baseline + 4 candidate models<br/>src/train.py · training/flow.py"]
    end

    subgraph TRACK["MLflow server (mlflow service)"]
        RUNS["Experiment tracking<br/>params · metrics · models"]
        REG["Model Registry<br/>hotel-cancellation-model @champion"]
    end

    FIT -->|"log runs"| RUNS
    FIT -->|"register best model"| REG

    subgraph SERVE["Serving"]
        USER((Revenue manager)) -->|"fills in booking form"| UI["Frontend · Flask<br/>(frontend service, :8501)"]
        UI -->|"HTTP POST /predict"| API["Model API · FastAPI<br/>(api service, :8000)"]
        API -->|"probability, risk level,<br/>top SHAP factors"| UI
    end

    REG -->|"load @champion"| API

    SIM["Traffic simulator<br/>unseen test bookings · --drift"] -->|"HTTP POST /predict"| API

    subgraph STORE["PostgreSQL (postgres service)"]
        PRED[("predictions")]
        GT[("ground_truth")]
        DM[("drift_metrics")]
    end

    API -->|"log every prediction"| PRED
    SIM -->|"true outcome"| GT
    PRED --> EVJ["Evidently drift job<br/>(monitoring service, every 60 s)"]
    GT --> EVJ
    EVJ -->|"data drift + ROC-AUC"| DM

    API -->|"/metrics"| PROM["Prometheus"]
    PROM --> GRAF["Grafana dashboards + alert<br/>(provisioned as code)"]
    DM --> GRAF
    GRAF -.->|"drift alert (webhook)"| RETR["Retrainer · FastAPI<br/>(retrainer service)"]
    RETR -.->|"re-runs the training flow"| FIT

    subgraph GHA["GitHub Actions"]
        CI["CI: ruff + pytest + integration test<br/>on every push / PR"]
        CD["CD: build images → GHCR<br/>on merge to main"]
    end
```

The solid arrows show what calls or feeds what. A user's request goes **Frontend → Model API → MLflow champion
model**, and every prediction is logged to PostgreSQL, where the Evidently job compares it with reference data: a held-out
half of the out-of-time test period that the simulator never sends (see [Drift job](#drift-job-monitoringdrift_jobpy-service-monitoring)
for why it is not the training period). The dashed arrows are the retraining path: when the drift alert fires, Grafana sends a webhook to the
`retrainer` service, which re-runs the Prefect training flow and moves `@champion` to the new best model, with no
manual step (see [Retraining](#retraining)).

---

## Repository structure

```
├── docker-compose.yml          ← the whole stack (8 services); `docker compose up -d --build`
├── .env.example                ← copy to .env (git-ignored) for local passwords
├── .github/workflows/
│   ├── ci.yml                  ← lint + unit tests + API-container integration test on every push / PR
│   └── cd.yml                  ← build images on PRs, publish to GHCR on merge to main
├── data/hotel_bookings.csv     ← raw dataset (Kaggle, CC BY 4.0)
├── src/                        ← cleaning, out-of-time split, feature engineering, training (from INSY 674)
├── training/                   ← Prefect training flow, retrainer webhook service, Dockerfile
├── api/                        ← FastAPI model service: /predict, /health, /metrics, SHAP top factors (see Model API)
├── frontend/                   ← Flask web form that calls the API
├── monitoring/                 ← traffic simulator, Evidently drift job, monitoring tables
├── infra/
│   ├── mlflow/                 ← MLflow server image
│   ├── postgres/               ← database init script
│   ├── prometheus/             ← scrape config
│   └── grafana/                ← data sources, dashboards and alert rule (as code)
├── tests/                      ← unit tests + tests/integration (API and frontend containers)
└── docs/images/                ← screenshots used in this README
```

---

## Quick start (local)

```bash
# 1. environment (Python 3.11)
conda create -n mlops python=3.11 -y
conda activate mlops
pip install -r requirements-dev.txt
# macOS only: XGBoost needs the OpenMP runtime
conda install -c conda-forge llvm-openmp -y

# 2. lint + tests (same as CI)
ruff check .
pytest -v

# 3. train models and register the best one in MLflow
python -m src.train

# 4. open the MLflow UI at http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`python -m src.train` logs one run per candidate model (baseline, logistic regression, random forest, two
XGBoost settings) with parameters and metrics. It then registers the best model as
`hotel-cancellation-model` with the alias `champion`.

---

## Run the full stack (docker compose)

```bash
cp .env.example .env              # once: local passwords (git-ignored, never commit .env)
docker compose up -d --build      # start everything
docker compose ps                 # check that all services are Up / healthy
docker compose down               # stop (add -v to also delete the databases)
```

| Service | URL on your computer | What it does |
|---|---|---|
| PostgreSQL | `localhost:5433` | `mlops` database (predictions, ground truth, drift metrics) and `mlflow` database |
| MLflow | http://localhost:5001 | Experiment tracking and model registry (runs in Postgres, artifacts in a volume) |
| Prometheus | http://localhost:9090 | Scrapes the model API's `/metrics` |
| Grafana | http://localhost:3000 | Dashboards and alerts, provisioned from `infra/grafana` (dashboards as code) |
| Model API | http://localhost:8000/docs | FastAPI service: `/predict`, `/health`, `/metrics`; loads `hotel-cancellation-model@champion` from MLflow and logs every prediction to Postgres |
| **Frontend** | **http://localhost:8501** | Web form for one booking: shows the cancellation probability, risk level and the top reasons (SHAP) |
| Training | (runs once, then exits) | Prefect flow: trains the candidates and registers the champion if none exists yet; the API waits for it |
| Retrainer | (internal, port 8000) | Receives the Grafana drift alert (`POST /retrain`) and re-runs the Prefect training flow in the background |
| Monitoring | (background) | Evidently drift job every 60 s; the same image runs the traffic simulator |

To log training runs to the MLflow server in Docker instead of the local `mlflow.db`:

```bash
MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.train
```

Ports 5001 and 5433 avoid clashes with macOS AirPlay (port 5000) and a locally installed Postgres (port 5432).
On a fresh start the **training** service trains and registers the champion model (about 1–2 minutes), and the API
and frontend start once it has finished. No manual step is needed.

> **Docker memory:** give Docker Desktop at least **6–8 GB** of memory (Settings → Resources). With the default
> limit, training the baseline and the four candidate models in parallel with the other services can be killed (`exit 137`).

### Demo: normal traffic, then drift

```bash
# 1. normal traffic: unseen bookings from the out-of-time test period
docker compose run --rm monitoring python -m monitoring.simulate_traffic --n 450 --rps 5
# 2. injected drift (lead_time x3, adr x1.6, more Groups and Non Refund bookings)
docker compose run --rm monitoring python -m monitoring.simulate_traffic --n 900 --rps 5 --drift
```

After a couple of minutes the drift dashboard turns red and the **Data drift detected** alert fires (see
[Monitoring: normal traffic vs. injected drift](#monitoring-normal-traffic-vs-injected-drift)). About 30 s later
Grafana calls the retrainer, which trains and registers a new model version; follow it with
`docker compose logs -f retrainer` (see [Retraining](#retraining)).

### Teardown

```bash
docker compose down        # stop all services, keep data
docker compose down -v     # stop and delete databases, MLflow artifacts and Grafana state
```

---

## Training pipeline (Prefect, `training` service)

Training is orchestrated with **Prefect 3** (`training/flow.py`) and runs in its own container, so no local Python
environment is needed. The flow has three tasks: load and split the data → train the baseline and each candidate
model (one MLflow run each) → register the best model and move the `@champion` alias. Prefect starts a temporary local
API inside the container, so no Prefect server or Prefect Cloud account is needed.

### One-command startup

On `docker compose up`, the `training` service runs `python -m training.flow --only-if-missing`:

- if the MLflow registry has no champion yet, the flow trains, logs the runs to `http://mlflow:5000` and registers
  the best model;
- if a champion already exists, it skips training, so restarts stay fast;
- the API (and therefore the frontend) starts only after the training service has finished successfully.

**Validated on a clean environment** (`docker compose down -v && docker compose up -d --build` on macOS, Apple
Silicon): the flow trained and registered the champion in about 85 s, then the API and frontend came up healthy
with no manual step. This needs at least 6–8 GB of memory for Docker (see above).

### Retraining

Retraining is **automatic**. When the drift alert fires, Grafana sends it to the `retrainer` service
(`training/retrainer.py`, FastAPI, same image as `training`) at `POST http://retrainer:8000/retrain`. The retrainer
answers 202 at once and runs the Prefect training flow in the background: it trains the candidates again, registers a
new model version and moves `@champion` to it. It ignores *resolved* alerts and does not start a second run while one
is running (`tests/test_retrainer.py` checks all three cases with the flow mocked).

**Validated end to end** (clean `docker compose down -v && up -d --build`, then the drift demo): the alert fired,
Grafana called the retrainer, the flow trained four candidates and registered **Version 2** as the new champion
in about 75 s.

![Drift alert firing](docs/images/grafana_alert_history.png)
![Retrainer logs: the alert starts the Prefect training flow](docs/images/retrainer_logs.png)
![MLflow registry: Version 2 registered by the retrainer is the new champion](docs/images/mlflow_registry_v2.png)

The API keeps the model it loaded at start-up, so restart it to serve the new champion:

```bash
docker compose restart api
```

To retrain by hand instead:

```bash
docker compose run --rm training python -m training.flow
docker compose restart api        # the API caches the model it loaded at start-up
```

This logs a new set of runs and moves `@champion` to the new best model; after the restart the API serves it.

---

## Tools used

| Tool | Role in this project |
|---|---|
| **Docker Compose** | Starts and stops the whole stack (8 services) with one command |
| **Prefect 3** | Orchestrates training as a flow (load data → train candidates → register best) instead of a notebook |
| **MLflow** | Tracks every training run (parameters, metrics, models) and keeps the **Model Registry**; the `@champion` alias marks the model in production |
| **scikit-learn / XGBoost** | Leak-free preprocessing pipeline and the models (logistic regression, random forest, XGBoost) |
| **FastAPI** | Model API in its own container: input validation (422 on bad input), predictions with SHAP top factors, `/metrics` |
| **Flask** | Frontend in its own container: a form that calls the API and shows a readable result |
| **PostgreSQL** | Stores logged predictions, ground-truth outcomes, Evidently drift metrics, and MLflow's runs/registry |
| **Evidently** | Drift job: compares recent predictions' input features with reference data (data drift) and computes ROC-AUC / PR-AUC once true outcomes are known (model performance) |
| **Traffic simulator** | Python script that replays unseen test bookings to the API, with a `--drift` option |
| **Prometheus** | Scrapes the API's `/metrics`: request count, latency, errors, predictions by risk level |
| **Grafana** | Dashboards (API traffic, drift, model performance) and the drift alert, all provisioned from files in the repo |
| **GitHub Actions** | CI: ruff + pytest + an integration test against the running API container on every PR. CD: builds images and publishes them to GitHub Container Registry on merge to `main` |

---

## Model API (FastAPI, `api` service)

The API is the only component that touches the model: the frontend and the traffic simulator both call it over HTTP.
On the first request it loads `hotel-cancellation-model@champion` from the MLflow registry and keeps it in memory.
Interactive docs (Swagger UI): http://localhost:8000/docs.

| Endpoint | What it does |
|---|---|
| `POST /predict` | Validates one booking, returns the cancellation probability, risk level, model version and the top 5 SHAP factors, and logs the prediction to the `predictions` table |
| `GET /health` | Liveness check used by docker-compose and the integration test |
| `GET /metrics` | Prometheus metrics: request count and latency per endpoint and status, predictions per risk level, distribution of predicted probabilities, failed prediction logs |

**Request.** Only the information known when the booking is created. Six fields are required: `hotel`,
`arrival_date`, `lead_time`, `adr`, `deposit_type` and `market_segment`. The others (stay length, guests, meal, country,
customer type, …) default to the most common value in the training data, so a client can send a short form.
`booking_id` is optional; the API generates one if it is missing.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "booking_id": "demo-1", "hotel": "City Hotel", "arrival_date": "2017-06-10", "lead_time": 120,
  "adr": 95.5, "deposit_type": "No Deposit", "market_segment": "Online TA"}'
```

**Response** (example):

```json
{
  "booking_id": "demo-1",
  "cancel_probability": 0.4199,
  "risk_level": "medium",
  "model_version": "1",
  "top_factors": [
    {"feature": "country", "value": "PRT", "impact": 0.9908},
    {"feature": "agent", "value": "0", "impact": -0.683},
    {"feature": "deposit_type", "value": "No Deposit", "impact": -0.4213},
    {"feature": "lead_time", "value": 120, "impact": 0.2789},
    {"feature": "market_segment", "value": "Online TA", "impact": 0.1771}
  ]
}
```

- **Risk level:** `low` below 0.3, `medium` from 0.3, `high` from 0.6.
- **Top factors:** SHAP contributions in log-odds. A positive `impact` pushes towards a cancellation, a negative one
  towards a kept booking. If the explanation fails, `top_factors` is empty and the prediction is still returned.
- **Validation:** every field has a type and an allowed range or list of values (e.g. `lead_time` 0–800,
  `adr` 0–1000), and unknown fields are rejected. Invalid input gets **422** with a message per field, for example
  `"lead_time": "Input should be greater than or equal to 0"`.
- **Robustness:** if no champion model can be loaded, `/predict` answers **503** with the reason instead of crashing.
  If the database is down, the prediction is still returned and the failure is counted in `/metrics`.

---

## Frontend

Open http://localhost:8501, fill in a booking and press predict. The page calls `POST /predict` on the model API
(never the model directly) and shows the cancellation probability, the risk level and the top 5 factors pushing
the prediction up or down. Invalid input, API errors and timeouts are shown as readable messages. A collapsible
**View default booking assumptions** section lists the API defaults used for the fields the form does not ask for
(for example country = Portugal), so the user knows what the prediction assumes.

![Frontend](docs/images/frontend.png)

---

## Monitoring: normal traffic vs. injected drift

**Normal traffic** (450 unseen bookings from the out-of-time test period). The API is up with a p95 latency of
about 0.2 s and no server errors. The drift job finds only **5%** of the features drifted (just `country`), well
under the 0.3 alert threshold, and ROC-AUC on the labelled bookings is **0.83**, close to the offline test score
(0.85).

![Model API dashboard under normal traffic](docs/images/grafana_api_normal.png)
![Drift dashboard under normal traffic](docs/images/grafana_drift_normal.png)

**After injecting drift** (900 bookings with `--drift`), the share of drifted features jumps to **47–53%** in
every run (`adr`, `adults`, `lead_time`, `market_segment`, `deposit_type`, …), Evidently flags dataset drift,
ROC-AUC on labelled bookings drops from 0.83 to **0.70**, and the **Data drift detected** alert fires. Grafana
sends it to the retrainer, which retrains the model automatically (see [Retraining](#retraining)).

![Drift dashboard after injecting drift](docs/images/grafana_drift_after.png)
![Drift alert firing](docs/images/grafana_alert_firing.png)

---

## Tests

`pytest` runs on every push and PR (`ci.yml`), and the `integration` job starts the API container and calls it.

| Rubric category | Examples (in `tests/`) |
|---|---|
| Data validation | `test_required_columns_present`, `test_target_is_binary_and_not_missing` |
| Preprocessing | `test_feature_engineer_known_input`, `test_no_leaky_columns_after_feature_engineering` |
| Model vs. baseline | `test_model_beats_naive_baseline` |
| Sensible predictions | `test_predictions_are_valid_probabilities`, `test_non_refundable_deposit_raises_cancel_probability` |
| Drift / alert logic | `test_injected_drift_is_flagged_and_triggers_retraining`, `test_normal_traffic_is_not_flagged` |
| Retraining trigger | `tests/test_retrainer.py`: firing alert starts the flow, resolved alert ignored, no second run while one is running |
| Integration | `tests/integration/test_api_container.py`: health, real prediction, bad input → 422, `/metrics`; `tests/integration/test_frontend_container.py`: frontend health, home page, real prediction through the API, invalid booking |

---

## Experiment tracking (MLflow)

Every training run is logged to MLflow with its parameters and metrics, evaluated on the out-of-time test set:

| Run | ROC-AUC | PR-AUC |
|---|---|---|
| baseline_segment_rate (today's rule of thumb) | 0.691 | 0.611 |
| logistic_regression | 0.831 | 0.777 |
| random_forest | 0.841 | 0.793 |
| xgboost_deep | 0.851 | 0.802 |
| **xgboost_shallow** (registered) | **0.852** | **0.803** |

**Why `xgboost_shallow`?** `src/train.py` registers the run with the highest test ROC-AUC. The two XGBoost
models are within 0.002 of each other, which is within noise; the shallow one is also simpler (300 trees of
depth 4 vs. 500 of depth 8), so it is faster to serve and less likely to overfit.
*Known limitation:* both `src/train.py` and the Prefect flow select the model on the test set, which leaks a little
information into the choice (see [Known limitations](#known-limitations-and-next-steps)).

![MLflow runs](docs/images/mlflow_runs.png)

The best run is registered in the MLflow Model Registry as `hotel-cancellation-model`. The `@champion`
alias points at the version the API will serve.

![MLflow model registry](docs/images/mlflow_registry.png)

---

## Monitoring dashboards (Grafana)

Dashboards are stored as JSON in `infra/grafana/dashboards/` and loaded automatically when Grafana starts
(dashboards as code). Open http://localhost:3000 → **Dashboards → Hotel MLOps**.

| Dashboard | Panels | Source |
|---|---|---|
| System overview | Which Prometheus scrape targets are up | Prometheus |
| Model API | API status, requests/s, p95 latency, server-error rate (5xx), invalid-input rate (4xx), predictions in range, request rate by status, p50/p95/p99 latency, risk-level mix, mean predicted cancellation probability | Prometheus (`/metrics` of the model API) |
| Drift & model performance | Share of drifted features (latest + over time, with the 0.3 alert threshold), dataset-drift verdict, predictions per window, mean predicted probability per window, ROC-AUC / PR-AUC on labelled bookings, latest drift-job runs | PostgreSQL (`drift_metrics`, written by the Evidently drift job) |

The risk-level mix and the mean predicted probability are **prediction-drift** signals: if incoming bookings change,
the model's outputs shift before we have the true outcomes. Data drift on the input features is computed separately by
Evidently (monitoring service).

### Alerting (as code)

`infra/grafana/provisioning/alerting/drift-alert.yml` defines the alert **Data drift detected**: it fires when the
**last two** drift-job runs both found more than **30%** of the input features drifted (`share_drifted_columns > 0.3`),
so one noisy window does not trigger it. The alert is linked to the *Share of drifted features over time* panel and
appears under **Alerting → Alert rules** in Grafana.

**Alert → retraining.** `infra/grafana/provisioning/alerting/retrain-webhook.yml` defines a **webhook contact
point** and the **notification policy**: when the alert fires, Grafana sends it as JSON to
`POST http://retrainer:8000/retrain`, the service that starts the Prefect training flow. The policy waits 30 s after
the alert fires, repeats at most every 4 hours while drift persists, and does not send the *resolved* message, so
recovery from drift never starts a training run. The contact point and policy appear under **Alerting → Contact
points / Notification policies** (marked *Provisioned*).

To change a dashboard: edit it in Grafana, use **Export → Export as JSON**, and replace the file in
`infra/grafana/dashboards/` in a pull request.

### Monitoring tables (PostgreSQL, `mlops` database)

All three tables share `booking_id`, so predictions can be joined with their true outcome.
The monitoring tables are defined in `monitoring/db.py` and created automatically on first connection.

| Table | Written by | One row per | Key columns |
|---|---|---|---|
| `predictions` | Model API | prediction | `created_at`, `booking_id`, `cancel_probability`, `risk_level`, `features` (JSON) |
| `ground_truth` | Traffic simulator | booking sent | `booking_id`, `is_canceled` (0/1), `recorded_at` |
| `drift_metrics` | Evidently drift job | drift-job run | `computed_at`, `window_start`, `window_end`, `n_predictions`, `share_drifted_columns` (0–1), `dataset_drift`, `drifted_columns` (JSON list), `mean_cancel_probability`, `n_labeled`, `roc_auc`, `pr_auc` |

`roc_auc` / `pr_auc` are empty when no true labels are available yet for the window (label delay).
Grafana's drift panels and the drift alert read `share_drifted_columns` from this table.

### Traffic simulator (`monitoring/simulate_traffic.py`)

Sends **unseen** bookings to the model API one by one. They come from the out-of-time test period
(arrivals from May 2017), split into two random halves: the simulator replays the *live* half, the drift
job uses the other half as its *reference*. Each request gets a `booking_id`; the true outcome
`is_canceled` is never sent to the API but stored in `ground_truth`, so the drift job can compute ROC-AUC.

With the stack running (`docker compose up -d --build`), the simulator runs inside the monitoring image:

```bash
docker compose run --rm monitoring python -m monitoring.simulate_traffic --n 300 --rps 5          # normal traffic
docker compose run --rm monitoring python -m monitoring.simulate_traffic --n 300 --rps 5 --drift  # injected drift
```

`--drift` simulates a change in the booking population (a group-travel promotion booked far ahead):
`lead_time` ×3, `adr` ×1.6, +1 adult, +2 week nights, 60% *Groups* segment, 50% *Transient-Party*
customers, 50% via travel agents (*TA/TO*) and 30% *Non Refund* deposits.
Values stay within the API's allowed ranges, so drifted bookings are still valid requests.

### Drift job (`monitoring/drift_job.py`, service `monitoring`)

Every 60 s the job takes the predictions logged in the last 5 minutes and:

1. compares 19 input features with the reference using **Evidently** (`DataDriftTable`; with a reference
   of more than 1,000 rows Evidently uses Wasserstein distance for numerical and Jensen-Shannon distance
   for categorical features, threshold 0.1),
2. joins `ground_truth` on `booking_id` and computes ROC-AUC / PR-AUC when labels are available,
3. writes one row to `drift_metrics`. Above 30% drifted features it sets `dataset_drift = true` and logs a
   `DRIFT ALERT` (same threshold as the Grafana alert, which triggers retraining). Windows with fewer than
   30 predictions are skipped.

Logs: `docker compose logs -f monitoring`.

**Why the reference is the test period, not the training data:** the training period (2015 – Apr 2017)
already differs from May – Aug 2017 in about half of the features (summer season, growth of online
bookings), so it would raise a drift alert all the time. With a reference from the period the champion
was validated on, normal traffic stays around 5–10% drifted features and injected drift reaches ~45%.


---

## CI/CD (GitHub Actions)

| Workflow | Runs on | What it does |
|---|---|---|
| `ci.yml` · `lint-and-test` | every push and pull request | `ruff check .` (lint) and `pytest` (unit tests). Required to pass before a PR can be merged. |
| `ci.yml` · `integration` | every push and pull request, after `lint-and-test` | Trains and registers a champion model, builds the API and frontend images, starts both containers on one Docker network (the frontend calls the real API) and runs `tests/integration` against them with real HTTP requests (health, prediction, bad input → 422, `/metrics`, frontend pages). Container logs are printed if it fails. |
| `cd.yml` | pull requests | Builds every Docker image (no push), so a broken Dockerfile is caught before merging. |
| `cd.yml` | merge to `main` | Builds the images for `linux/amd64` and `linux/arm64` and publishes them to GitHub Container Registry as `ghcr.io/zhangaiyou07/hotel-mlops-<service>:latest` and `:sha-<commit>`. |

Publishing uses the built-in `GITHUB_TOKEN`, so no extra accounts or secrets are needed. To publish a new
service, add an entry (name, build context, Dockerfile) to the `matrix` in `.github/workflows/cd.yml`.

Published images: https://github.com/zhangaiyou07?tab=packages&repo_name=hotel-cancellation-mlops

---

## Known limitations and next steps

- **Model selection on the test set.** The candidate with the best out-of-time test ROC-AUC is registered, so the
  test score is slightly optimistic. Next step: select with time-aware cross-validation on the training period and
  keep the test set for the final evaluation only.
- **Model refresh requires an API restart.** After retraining registers a new `@champion`, the API must be restarted to load the updated model because the model is cached.
- **Not done yet:** hyperparameter search (e.g. Optuna) and a fairness check across customer types.
- **Resources:** the full stack needs about 6–8 GB of memory for Docker.

---

## How we work (Git workflow)

1. `main` is protected: no direct pushes. Every change goes through a pull request.
2. One branch per change, named by type: `feature/…`, `fix/…`, `docs/…`.
3. The PR description says **what changed** and **how it was tested**.
4. A teammate who is not the author reviews it with real comments and approves it.
5. CI (lint, unit tests and the API-container integration test) must pass before merging. We merge with a merge commit, never squash.
6. No secrets in the repo: credentials live in a local `.env` (git-ignored) or in GitHub Actions secrets.

---
