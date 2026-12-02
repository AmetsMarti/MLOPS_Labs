"""Unit testing of the business logic."""

from pathlib import Path

from PIL import Image

from business.inference import CLASSES, make_prediction
from business.preprocessing import resize_image

IMAGE_PATH = Path(__file__).parent / "data" / "pillow-logo.webp"


def test_make_prediction_returns_known_class():
    with Image.open(IMAGE_PATH) as image:
        for _ in range(20):
            assert make_prediction(image) in CLASSES


def test_resize_image():
    image = Image.new("RGB", (10, 10))
    resized = resize_image(image, 100, 50)
    assert resized.size == (100, 50)
    assert resized.mode == "RGB"
