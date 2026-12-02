import random

from PIL.Image import Image as ImageType

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


def make_prediction(image: ImageType) -> str:
    return random.choice(CLASSES)
