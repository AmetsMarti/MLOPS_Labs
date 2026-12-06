"""
REST API of the image classifier built with FastAPI.

Endpoints:
    GET  /        home page with a link to the interactive documentation
    GET  /health  health check
    POST /predict predict the class of an uploaded image
    POST /resize  resize an uploaded image to width x height
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from business.inference import Classifier, ModelNotTrainedError, load_classifier
from business.preprocessing import resize_image

MAX_DIMENSION = 4096


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    app.state.classifier = load_classifier()
    yield


app = FastAPI(
    title="API of the Image Classifier",
    description="API to classify and preprocess images using the business logic",
    version="0.1.0",
    lifespan=lifespan,
)

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health(request: Request):
    """Health check with the metadata of the model loaded in production."""
    classifier: Classifier = request.app.state.classifier
    if classifier.metadata:
        return {"status": "ok", "model": classifier.metadata}
    return {"status": "ok"}


async def _load_image(file: UploadFile) -> Image.Image:
    """Read an uploaded file and decode it as an RGB image."""
    try:
        with Image.open(BytesIO(await file.read())) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc


@app.post("/predict")
async def predict(request: Request, file: Annotated[UploadFile, File()]):
    """Predict the class of the uploaded image."""
    image = await _load_image(file)
    classifier: Classifier = request.app.state.classifier
    try:
        prediction = await run_in_threadpool(classifier.predict, image)
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"prediction": prediction}


@app.post("/resize")
async def resize(
    file: Annotated[UploadFile, File()],
    width: Annotated[int, Form()],
    height: Annotated[int, Form()],
):
    """Resize the uploaded image to width x height and return it as JPEG."""
    if not (1 <= width <= MAX_DIMENSION and 1 <= height <= MAX_DIMENSION):
        raise HTTPException(
            status_code=400,
            detail=f"Width and height must be between 1 and {MAX_DIMENSION}",
        )

    image = await _load_image(file)
    resized = resize_image(image, width, height)

    buffer = BytesIO()
    resized.save(buffer, format="JPEG")
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
