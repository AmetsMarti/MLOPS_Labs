"""Unit testing of the business logic."""

from pathlib import Path

import pytest
from PIL import Image

from business.inference import (
    ModelNotTrainedError,
    PetClassifier,
    UnavailableClassifier,
    load_classifier,
)
from business.preprocessing import IMAGE_SIZE, preprocess_image, resize_image

IMAGE_PATH = Path(__file__).parent / "data" / "pillow-logo.webp"


class FakeInput:
    name = "input"


class FakeSession:
    def __init__(self) -> None:
        self.input_feed = None

    def get_inputs(self):
        return [FakeInput()]

    def run(self, output_names, input_feed):
        self.input_feed = input_feed
        return [[[0.0, 1.0, 0.0]]]


def test_pet_classifier_returns_class():
    session = FakeSession()
    classifier = PetClassifier(session, ["cat", "dog", "bird"])
    with Image.open(IMAGE_PATH) as image:
        assert classifier.predict(image) == "dog"

    tensor = session.input_feed["input"]
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert str(tensor.dtype) == "float32"
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_load_classifier_missing_model(tmp_path):
    classifier = load_classifier(tmp_path)
    assert isinstance(classifier, UnavailableClassifier)
    with pytest.raises(ModelNotTrainedError):
        classifier.predict(Image.new("RGB", (10, 10)))


def test_load_classifier_missing_labels(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"fake")
    classifier = load_classifier(tmp_path)
    assert isinstance(classifier, UnavailableClassifier)
    with pytest.raises(ModelNotTrainedError):
        classifier.predict(Image.new("RGB", (10, 10)))


@pytest.mark.parametrize(("env_value", "expected"), [(None, 2), ("3", 3)])
def test_load_classifier_sets_intra_op_num_threads(
    tmp_path, monkeypatch, env_value, expected
):
    (tmp_path / "model.onnx").write_bytes(b"fake")
    (tmp_path / "class_labels.json").write_text('{"classes": ["cat"]}')
    if env_value is None:
        monkeypatch.delenv("ORT_INTRA_OP_THREADS", raising=False)
    else:
        monkeypatch.setenv("ORT_INTRA_OP_THREADS", env_value)

    captured = {}

    def fake_session(path, sess_options=None, providers=None):
        captured["sess_options"] = sess_options
        captured["providers"] = providers
        return FakeSession()

    monkeypatch.setattr("business.inference.ort.InferenceSession", fake_session)

    classifier = load_classifier(tmp_path)
    assert isinstance(classifier, PetClassifier)
    assert captured["sess_options"].intra_op_num_threads == expected
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_load_classifier_reads_metadata(tmp_path, monkeypatch):
    (tmp_path / "model.onnx").write_bytes(b"fake")
    (tmp_path / "class_labels.json").write_text('{"classes": ["cat"]}')
    (tmp_path / "metadata.json").write_text(
        '{"model_name": "pet-classifier", "version": "2", "test_accuracy": 0.83}'
    )
    monkeypatch.setattr(
        "business.inference.ort.InferenceSession",
        lambda *args, **kwargs: FakeSession(),
    )

    classifier = load_classifier(tmp_path)
    assert isinstance(classifier, PetClassifier)
    assert classifier.metadata == {
        "model_name": "pet-classifier",
        "version": "2",
        "test_accuracy": 0.83,
    }


def test_preprocess_image():
    image = Image.new("RGB", (10, 10), color=(255, 0, 0))
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert str(tensor.dtype) == "float32"
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_resize_image():
    image = Image.new("RGB", (10, 10))
    resized = resize_image(image, 100, 50)
    assert resized.size == (100, 50)
    assert resized.mode == "RGB"
