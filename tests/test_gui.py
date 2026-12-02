"""Unit testing of the Gradio GUI."""

from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from gui import app as gui


def fake_response(status_code, payload):
    response = MagicMock()
    response.ok = status_code < 400
    response.status_code = status_code
    response.json.return_value = payload
    return response


def test_gui_returns_prediction():
    image = Image.new("RGB", (10, 10))
    with patch.object(
        gui.requests, "post", return_value=fake_response(200, {"prediction": "sea"})
    ) as post:
        assert gui.predict(image) == "sea"
    assert post.call_args.args[0].endswith("/predict")
    assert post.call_args.kwargs["files"]["file"][0] == "image.jpg"


def test_gui_shows_api_error():
    error = fake_response(400, {"detail": "Invalid image file"})
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(Image.new("RGB", (10, 10))) == (
            "Error 400: Invalid image file"
        )


def test_gui_shows_error_without_json():
    error = fake_response(500, None)
    error.json.side_effect = ValueError("no JSON")
    error.text = "Internal Server Error"
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(Image.new("RGB", (10, 10))) == (
            "Error 500: Internal Server Error"
        )


def test_gui_handles_timeout():
    with patch.object(gui.requests, "post", side_effect=requests.exceptions.Timeout()):
        assert "did not answer in time" in gui.predict(Image.new("RGB", (10, 10)))


def test_gui_handles_connection_error():
    with patch.object(
        gui.requests, "post", side_effect=requests.exceptions.ConnectionError("down")
    ):
        assert "could not connect" in gui.predict(Image.new("RGB", (10, 10)))


def test_gui_requires_image():
    with patch.object(gui.requests, "post") as post:
        assert gui.predict(None) == "Error: an image is required"
    post.assert_not_called()
