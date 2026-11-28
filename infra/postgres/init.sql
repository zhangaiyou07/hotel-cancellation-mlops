-- Runs once, the first time the Postgres volume is created.
-- The `mlops` database (predictions, ground truth, drift metrics) is created by POSTGRES_DB.
-- MLflow gets its own database so its tables never mix with ours.
CREATE DATABASE mlflow;
