from PIL.Image import Image as ImageType, Resampling
def resize_image(image: ImageType, height:int, width:int) -> ImageType:

    img = image.resize((width, height), resample=Resampling.BILINEAR)
    return img
