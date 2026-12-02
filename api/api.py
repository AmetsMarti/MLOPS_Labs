"""
REST API of the image classifier built with FastAPI.

Endpoints:
    GET  /        home page with a link to the interactive documentation
    GET  /health  health check
"""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

app = FastAPI(
    title="API of the Image Classifier",
    description="API to classify images using the business logic",
    version="0.1.0",
)

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Health check: it answers while the API is running."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
