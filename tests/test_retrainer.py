from unittest.mock import Mock

from fastapi.testclient import TestClient

from training import retrainer

client = TestClient(retrainer.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_firing_alert_triggers_retraining(monkeypatch):
    mock_run = Mock(side_effect=retrainer.training_lock.release)
    monkeypatch.setattr(retrainer, "run_retraining", mock_run)

    response = client.post("/retrain", json={"status": "firing"})

    assert response.status_code == 202
    assert response.json()["status"] == "retraining_started"
    mock_run.assert_called_once()


def test_resolved_alert_is_ignored(monkeypatch):
    mock_run = Mock()
    monkeypatch.setattr(retrainer, "run_retraining", mock_run)

    response = client.post("/retrain", json={"status": "resolved"})

    assert response.status_code == 202
    assert response.json()["status"] == "ignored"
    mock_run.assert_not_called()


def test_concurrent_retraining_is_prevented(monkeypatch):
    mock_run = Mock()
    monkeypatch.setattr(retrainer, "run_retraining", mock_run)

    retrainer.training_lock.acquire()
    try:
        response = client.post("/retrain", json={"status": "firing"})

        assert response.status_code == 202
        assert response.json()["status"] == "already_running"
        mock_run.assert_not_called()
    finally:
        retrainer.training_lock.release()
