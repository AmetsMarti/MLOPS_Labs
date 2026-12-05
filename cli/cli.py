import click
from PIL import Image

from business.inference import ModelNotTrainedError, load_classifier
from business.preprocessing import resize_image


@click.group()
def cli():
    pass


@cli.group()
def preprocessing():
    """Preprocessing module commands"""


@cli.group()
def model():
    "Inference module commands"


@preprocessing.command("resize")
@click.argument("image_path", type=str)
@click.argument("width", type=int)
@click.argument("height", type=int)
def resize_cli(image_path, width, height):
    """Resize an image to width x height"""
    try:
        with Image.open(image_path) as image:
            img = resize_image(image, width, height)
            img.convert("RGB").save("resized.jpeg")

    except (OSError, ValueError) as e:
        click.echo("Error when resizing image: " + str(e))


@model.command("predict")
@click.argument("image_path", type=str)
def make_prediction_cli(image_path):
    "Predict the class of the given image"
    try:
        with Image.open(image_path) as image:
            classifier = load_classifier()
            click.echo(classifier.predict(image))
    except (OSError, ValueError, ModelNotTrainedError) as e:
        click.echo("Error when making prediction " + str(e))


if __name__ == "__main__":
    cli()
