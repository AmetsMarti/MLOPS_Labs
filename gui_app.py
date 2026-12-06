"""Hosting of the Gradio GUI on Modal as a service independent from the API."""

import os
import sys
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements("gui/requirements.txt")
    .add_local_dir("gui", remote_path="/root/gui")
)

app = modal.App("mlops-labs-gui")
cache = modal.Volume.from_name("mlops-labs-gui-cache", create_if_missing=True)

API_URL = os.environ.get("API_URL", "")
if not API_URL:
    raise RuntimeError("API_URL must be set to deploy the GUI")

backend = modal.Secret.from_dict({"API_URL": API_URL})


@app.function(
    image=image,
    secrets=[backend],
    volumes={"/tmp/gradio": cache},
    max_containers=1,
    scaledown_window=60 * 60,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():
    """Mount the Gradio app on a FastAPI app and return it to Modal."""
    cache_dir = Path("/tmp/gradio")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GRADIO_TEMP_DIR", str(cache_dir))
    os.environ.setdefault("TMPDIR", str(cache_dir))

    sys.path.insert(0, "/root")
    import gradio as gr
    from fastapi import FastAPI

    from gui.app import demo

    return gr.mount_gradio_app(FastAPI(), demo, path="/")
