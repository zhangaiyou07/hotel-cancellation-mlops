"""Prefect training flow: load data -> train candidates -> register the best as @champion."""
import argparse
import os

import mlflow
from mlflow import MlflowClient
from prefect import flow, task

from src import train as t


@task
def load_data():
    df = t.basic_clean(t.load_raw())
    return t.temporal_split(df)


@task
def train_candidate(name, spec, train, test):
    model, kind, params = spec
    X_tr, y_tr = train.drop(columns=[t.TARGET]), train[t.TARGET]
    X_te, y_te = test.drop(columns=[t.TARGET]), test[t.TARGET]
    with mlflow.start_run(run_name=name) as run:
        pipe = t.make_pipeline(model, kind=kind).fit(X_tr, y_tr)
        metrics = t.evaluate(y_te, pipe.predict_proba(X_te)[:, 1])
        mlflow.log_params({"model_type": name, "preprocessing": kind, **params})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model", skops_trusted_types=t.SKOPS_TRUSTED_TYPES)
    return run.info.run_id, metrics["roc_auc"]


@task
def register_best(results):
    run_id, auc = max(results, key=lambda r: r[1])
    version = mlflow.register_model(f"runs:/{run_id}/model", t.REGISTERED_MODEL_NAME)
    MlflowClient().set_registered_model_alias(t.REGISTERED_MODEL_NAME, t.CHAMPION_ALIAS, version.version)
    return version.version, auc


def champion_exists():
    try:
        MlflowClient().get_model_version_by_alias(t.REGISTERED_MODEL_NAME, t.CHAMPION_ALIAS)
        return True
    except Exception:
        return False


@flow(name="hotel-cancellation-training")
def training_flow(only_if_missing: bool = False):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(t.EXPERIMENT_NAME)
    if only_if_missing and champion_exists():
        print("champion already registered, skipping training")
        return None
    train, test = load_data()
    results = [train_candidate(n, s, train, test) for n, s in t.candidate_models().items()]
    return register_best(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only-if-missing", action="store_true")
    print(training_flow(only_if_missing=p.parse_args().only_if_missing))
