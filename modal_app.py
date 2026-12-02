"""Hosting of the API on Modal using the Docker image published in Docker Hub."""

import os
import sys

import modal

DOCKER_IMAGE = os.environ.get(
    "DOCKER_IMAGE", "docker.io/ametslortek/mlops-labs-api:latest"
)
image = modal.Image.from_registry(DOCKER_IMAGE)
app = modal.App("mlops-labs-api")


@app.function(image=image, scaledown_window=120)
@modal.asgi_app()
def serve():
    """Return the FastAPI application included in the image."""
    sys.path.insert(0, "/app")
    from api.api import app as fastapi_app

    return fastapi_app
