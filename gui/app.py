"""Gradio GUI of the image classifier (frontend)."""

import io
import os

import gradio as gr
import requests
from PIL import Image

API_URL = (os.environ.get("API_URL") or "http://localhost:8000").rstrip("/")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "60"))


def predict(image: Image.Image | None) -> str:
    """Call the /predict endpoint and return the predicted class or an error."""
    if image is None:
        return "Error: an image is required"

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")

    files = {"file": ("image.jpg", buffer.getvalue(), "image/jpeg")}
    try:
        response = requests.post(f"{API_URL}/predict", files=files, timeout=TIMEOUT)
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return str(response.json()["prediction"])

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return f"Error {response.status_code}: {detail}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Image"),
    outputs=gr.Textbox(label="Predicted class"),
    title="Image classifier",
    description=(
        "Upload an image to get its predicted class. "
        "The first request may take a while if the API is starting."
    ),
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
