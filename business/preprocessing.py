from PIL.Image import Image as ImageType
from PIL.Image import Resampling


def resize_image(image: ImageType, width: int, height: int) -> ImageType:
    img = image.resize((width, height), resample=Resampling.BILINEAR)
    return img
