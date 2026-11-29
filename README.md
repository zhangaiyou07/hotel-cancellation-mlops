# 🏨 Hotel Booking Cancellation — End-to-End MLOps

INSY 684 group project (McGill MMA, Fall 2026). We take the hotel-cancellation model we built in INSY 674
([original repo](https://github.com/zhangaiyou07/hotel-cancellation-prediction)) and turn it into a
production-style ML system: orchestrated training, experiment tracking, a model registry, a containerized
API + frontend, and monitoring for drift.

**Team:** Group 8

| Member | GitHub | Responsibility | Feature branch |
|---|---|---|---|
| Zijia Zhang | [@zhangaiyou07](https://github.com/zhangaiyou07) | Dashboards & alerts (Prometheus, Grafana), CD to GHCR, docker-compose integration | `feature/dashboards-cicd` |
| Zexi Liu | [@zexisui](https://github.com/zexisui) | Training pipeline (Prefect), MLflow server, hyperparameter tuning, retraining | `feature/training-pipeline` |
| Cassie Yang | [@cass1eoo](https://github.com/cass1eoo) | Monitoring: traffic simulator, drift injection, Evidently, prediction store | `feature/monitoring` |
| Mo Zhou | [@MoZhou-vicky](https://github.com/MoZhou-vicky) | Model API (FastAPI), input validation, `/metrics`, integration test | `feature/model-api` |
| Siyu Liu | [@Siyu-Liu123](https://github.com/Siyu-Liu123) | Frontend, explainability (SHAP), final presentation | `feature/frontend` |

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

> The diagram shows the target architecture. Components marked *(planned)* are still being built.

```mermaid
flowchart LR
    subgraph Training["Training (Prefect flow)"]
        DATA[("hotel_bookings.csv")] --> PREP["Clean + feature engineering<br/>src/features.py"]
        PREP --> TRAIN["Train & compare models<br/>src/train.py"]
    end

    TRAIN -->|"params, metrics, models"| MLF["MLflow Tracking"]
    MLF -->|"best model"| REG["MLflow Model Registry<br/>alias: champion"]

    subgraph Serving["Serving (docker compose)"]
        USER((User)) --> FE["Frontend<br/>(planned)"]
        FE -->|"HTTP POST /predict"| API["Model API · FastAPI<br/>(planned)"]
        REG -->|"load champion"| API
    end

    SIM["Traffic simulator<br/>+ drift injection (planned)"] -->|"requests"| API
    API -->|"log inputs + predictions"| PG[("PostgreSQL<br/>(planned)")]
    PG --> EV["Evidently<br/>drift & performance (planned)"]
    EV -->|"drift metrics"| PG
    API -->|"/metrics"| PROM["Prometheus (planned)"]
    PROM --> GRAF["Grafana dashboards + alerts (planned)"]
    PG --> GRAF
    GRAF -.->|"drift alert triggers retraining"| TRAIN

    subgraph CICD["GitHub Actions"]
        CI["CI: ruff + pytest on every push / PR"]
        CD["CD: build images → GHCR on merge to main (planned)"]
    end
```

---

## Repository structure

```
├── .github/workflows/ci.yml   ← CI: lint + tests on every push and pull request
├── data/hotel_bookings.csv    ← raw dataset (Kaggle, CC BY 4.0)
├── src/
│   ├── features.py            ← cleaning, out-of-time split, leakage removal, feature engineering, pipelines
│   ├── evaluation.py          ← CV and metric helpers (from INSY 674)
│   └── train.py               ← trains candidate models, logs to MLflow, registers the best one
├── tests/                     ← unit tests (data validation, preprocessing, model sanity)
├── pyproject.toml             ← ruff + pytest configuration
├── requirements.txt           ← runtime dependencies
└── requirements-dev.txt       ← + test / lint tools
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

To log training runs to the MLflow server in Docker instead of the local `mlflow.db`:

```bash
MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.train
```

Ports 5001 and 5433 avoid clashes with macOS AirPlay (port 5000) and a locally installed Postgres (port 5432).
The API needs a registered `@champion` model in this MLflow server: run the training command above once after the
first `docker compose up`.

![Model API dashboard under normal traffic](docs/images/grafana_api_normal.png)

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
*Known limitation:* selecting the model on the test set leaks a little information. The Prefect training
pipeline will select on cross-validation within the training data and keep the test set for final evaluation.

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
appears under **Alerting → Alert rules** in Grafana. It is the trigger for retraining the model with the Prefect
training flow.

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
The drift alert should use `share_drifted_columns`, e.g.
`SELECT computed_at AS time, share_drifted_columns FROM drift_metrics ORDER BY computed_at`.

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
| `ci.yml` | every push and pull request | `ruff check .` (lint) and `pytest` (unit tests). Must pass before a PR can be merged. |
| `cd.yml` | pull requests | Builds every Docker image (no push), so a broken Dockerfile is caught before merging. |
| `cd.yml` | merge to `main` | Builds the images for `linux/amd64` and `linux/arm64` and publishes them to GitHub Container Registry as `ghcr.io/zhangaiyou07/hotel-mlops-<service>:latest` and `:sha-<commit>`. |

Publishing uses the built-in `GITHUB_TOKEN`, so no extra accounts or secrets are needed. To publish a new
service, add an entry (name, build context, Dockerfile) to the `matrix` in `.github/workflows/cd.yml`.

Published images: https://github.com/zhangaiyou07?tab=packages&repo_name=hotel-cancellation-mlops

---

## How we work (Git workflow)

1. `main` is protected: no direct pushes. Every change goes through a pull request.
2. One branch per change, named by type: `feature/…`, `fix/…`, `docs/…`.
3. The PR description says **what changed** and **how it was tested**.
4. A teammate who is not the author reviews it with real comments and approves it.
5. CI (ruff + pytest) must pass before merging. We merge with a merge commit, never squash.
6. No secrets in the repo: credentials live in a local `.env` (git-ignored) or in GitHub Actions secrets.

## Dockerized Training Service and Prefect Orchestration

The training pipeline is orchestrated using Prefect 3 and runs inside a dedicated Docker container without requiring a local Python or Conda environment.

### One-Command Startup

```bash
docker compose up -d --build
```

The training service automatically checks whether a champion model exists in the MLflow Model Registry.

- If no champion exists, the Prefect flow trains and evaluates candidate models, logs experiments to MLflow, and registers the best-performing model.
- If a champion already exists, the training service skips unnecessary retraining.
- The API service waits for the training service to complete successfully before starting.

### Manual Retraining

To force retraining, for example after a data drift alert:

```bash
docker compose run --rm training python -m training.flow
```

### MLflow Integration

The training service communicates with the MLflow tracking server through the internal Docker network at `http://mlflow:5000`.

Model parameters, evaluation metrics, and trained models are logged to MLflow. The selected model is registered as `hotel-cancellation-model` with the `champion` alias.

### Validation

The containerized Prefect training flow was successfully tested on macOS (Apple Silicon).

- Full training flow completed successfully.
- Best model ROC-AUC: 0.8525.
- Model registration and champion alias update succeeded.
- Automatic training skip was verified when a champion already existed.
- Docker Compose startup and API health checks passed in the existing environment.

A clean-environment startup without an existing champion remains to be validated.