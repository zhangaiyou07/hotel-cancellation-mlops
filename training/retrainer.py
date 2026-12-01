import logging
from threading import Lock

from fastapi import BackgroundTasks, FastAPI

from training.flow import training_flow

app = FastAPI(title="Hotel Cancellation Retrainer")
logger = logging.getLogger(__name__)
training_lock = Lock()


def run_retraining():
    try:
        training_flow(only_if_missing=False)
    except Exception:
        logger.exception("Retraining failed")
    finally:
        training_lock.release()


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/retrain", status_code=202)
def retrain(payload: dict, background_tasks: BackgroundTasks):
    if payload.get("status") != "firing":
        return {"status": "ignored"}

    if not training_lock.acquire(blocking=False):
        return {"status": "already_running"}

    background_tasks.add_task(run_retraining)
    return {"status": "retraining_started"}
