FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . ./frontend/

RUN useradd --create-home appuser

USER appuser

EXPOSE 8501

CMD ["gunicorn", "--bind", "0.0.0.0:8501", "--timeout", "30", "frontend.app:app"]