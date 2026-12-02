"""Integration testing of the API."""

import pytest
from fastapi.testclient import TestClient

from api.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_home_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Image Classifier API" in response.text


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
