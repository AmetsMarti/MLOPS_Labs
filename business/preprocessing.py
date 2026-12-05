import numpy as np
from PIL.Image import Image as ImageType
from PIL.Image import Resampling

IMAGE_SIZE = 224


def resize_image(image: ImageType, width: int, height: int) -> ImageType:
    img = image.resize((width, height), resample=Resampling.BILINEAR)
    return img


def preprocess_image(image: ImageType) -> np.ndarray:
    resized = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), resample=Resampling.BILINEAR
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(tensor[None, ...], dtype=np.float32)
