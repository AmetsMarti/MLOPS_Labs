"""Integration testing of the API."""

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from business.inference import ModelNotTrainedError

IMAGE_PATH = Path(__file__).parent / "data" / "pillow-logo.webp"
IMAGE_BYTES = IMAGE_PATH.read_bytes()


class FakeClassifier:
    def __init__(self):
        self.metadata = {"model_name": "pet-classifier", "version": "2"}

    def predict(self, image):
        return "dog"


class UnavailableClassifier:
    metadata = None

    def predict(self, image):
        raise ModelNotTrainedError("No trained model available")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("api.api.load_classifier", lambda: FakeClassifier())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(monkeypatch):
    monkeypatch.setattr("api.api.load_classifier", lambda: UnavailableClassifier())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def image_files():
    return {"file": ("image.webp", IMAGE_BYTES, "image/webp")}


def test_home_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Image Classifier API" in response.text


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": {"model_name": "pet-classifier", "version": "2"},
    }


def test_predict_endpoint(client, image_files):
    response = client.post("/predict", files=image_files)
    assert response.status_code == 200
    assert response.json()["prediction"] == "dog"


def test_health_endpoint_without_model(client_without_model):
    response = client_without_model.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_without_trained_model(client_without_model, image_files):
    response = client_without_model.post("/predict", files=image_files)
    assert response.status_code == 503
    assert response.json()["detail"] == "No trained model available"


def test_predict_invalid_image(client):
    files = {"file": ("image.jpg", b"not an image", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file"


def test_predict_missing_file(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_resize_endpoint(client, image_files):
    response = client.post(
        "/resize", files=image_files, data={"width": "100", "height": "50"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    with Image.open(BytesIO(response.content)) as image:
        assert image.size == (100, 50)
        assert image.mode == "RGB"


def test_resize_invalid_dimensions(client, image_files):
    response = client.post(
        "/resize", files=image_files, data={"width": "0", "height": "50"}
    )
    assert response.status_code == 400


def test_resize_invalid_image(client):
    files = {"file": ("image.jpg", b"not an image", "image/jpeg")}
    response = client.post(
        "/resize", files=files, data={"width": "100", "height": "50"}
    )
    assert response.status_code == 400


def test_resize_missing_parameters(client, image_files):
    response = client.post("/resize", files=image_files, data={"width": "100"})
    assert response.status_code == 422


def test_resize_missing_file(client):
    response = client.post("/resize", data={"width": "100", "height": "50"})
    assert response.status_code == 422


def test_resize_non_numeric_dimensions(client, image_files):
    response = client.post(
        "/resize", files=image_files, data={"width": "wide", "height": "50"}
    )
    assert response.status_code == 422


def test_resize_dimensions_too_large(client, image_files):
    response = client.post(
        "/resize", files=image_files, data={"width": "5000", "height": "50"}
    )
    assert response.status_code == 400
