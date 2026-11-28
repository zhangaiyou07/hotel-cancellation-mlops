# MLflow tracking server with the PostgreSQL driver.
# The version matches the mlflow client in requirements.txt / our conda env, so the API and training
# flow talk to a server that speaks the same API.
FROM python:3.11-slim

RUN pip install --no-cache-dir mlflow==3.18.0 "psycopg[binary]==3.3.9"

EXPOSE 5000
# The full `mlflow server ...` command (database URL, artifact store, allowed hosts) is in docker-compose.yml
