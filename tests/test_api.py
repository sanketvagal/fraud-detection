"""API endpoint tests."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from src.api.app import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_legit(client):
    tx = {"Time": 100.0, "Amount": 25.50}
    r = client.post("/predict", json=tx)
    assert r.status_code == 200
    data = r.json()
    assert "fraud_probability" in data
    assert isinstance(data["is_fraud"], bool)
    assert data["confidence"] in ("low", "medium", "high")


def test_predict_missing_required_field(client):
    r = client.post("/predict", json={"Time": 100.0})
    assert r.status_code == 422
