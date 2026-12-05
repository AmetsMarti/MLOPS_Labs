"""Integration testing of the CLI."""

from pathlib import Path

from click.testing import CliRunner
from PIL import Image

from business.inference import ModelNotTrainedError
from cli.cli import cli

IMAGE_PATH = Path(__file__).parent / "data" / "pillow-logo.webp"


class FakeClassifier:
    def predict(self, image):
        return "dog"


class UnavailableClassifier:
    def predict(self, image):
        raise ModelNotTrainedError("No trained model available")


def test_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Commands:" in result.output


def test_predict_cli(monkeypatch):
    monkeypatch.setattr("cli.cli.load_classifier", lambda: FakeClassifier())
    result = CliRunner().invoke(cli, ["model", "predict", str(IMAGE_PATH)])
    assert result.exit_code == 0
    assert result.output.strip() == "dog"


def test_predict_cli_without_trained_model(monkeypatch):
    monkeypatch.setattr("cli.cli.load_classifier", lambda: UnavailableClassifier())
    result = CliRunner().invoke(cli, ["model", "predict", str(IMAGE_PATH)])
    assert result.exit_code == 0
    assert "No trained model available" in result.output


def test_resize_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        cli, ["preprocessing", "resize", str(IMAGE_PATH), "100", "50"]
    )
    assert result.exit_code == 0
    with Image.open(tmp_path / "resized.jpeg") as image:
        assert image.size == (100, 50)
        assert image.mode == "RGB"


def test_predict_cli_invalid_image():
    result = CliRunner().invoke(cli, ["model", "predict", "missing.jpg"])
    assert result.exit_code == 0
    assert "Error when making prediction" in result.output


def test_resize_cli_invalid_image():
    result = CliRunner().invoke(
        cli, ["preprocessing", "resize", "missing.jpg", "100", "50"]
    )
    assert result.exit_code == 0
    assert "Error when resizing image" in result.output
