# MLOps Labs

[![CI](https://github.com/AmetsMarti/MLOPS_Labs/actions/workflows/CI.yml/badge.svg)](https://github.com/AmetsMarti/MLOPS_Labs/actions/workflows/CI.yml)



Image classifier project: business logic, CLI, FastAPI API, Gradio GUI,
Docker image and Modal deployment. Python 3.13 and uv.

GUI and backend are being served in modal, check out the application here:

![https://ametsmarti--mlops-labs-gui-ui.us-east.modal.run](https://ametsmarti--mlops-labs-gui-ui.us-east.modal.run)

## Setup

```bash
make install
```

## CLI

```bash
uv run python -m cli.cli model predict <image_path>
uv run python -m cli.cli preprocessing resize <image_path> <width> <height>
```

## API

```bash
make run-api
```

Serves on `http://localhost:8000`:

- `GET /` home page
- `GET /health` health check
- `POST /predict` image file -> predicted class
- `POST /resize` image file + `width`, `height` -> resized JPEG
- `GET /docs` interactive documentation

## GUI

With the API running:

```bash
make run-gui
```

Opens on `http://localhost:7860` and calls the API at `API_URL` (default
`http://localhost:8000`).

## Docker

```bash
make docker-build
make docker-run          # http://localhost:8000
make docker-run PORT=8001
```

## Deployment (Modal)

The CI/CD pipeline builds and pushes the image to Docker Hub and deploys the API and
the GUI on Modal. To deploy manually:

```bash
uv run modal token new
make modal-deploy         # uses DOCKER_IMAGE (default docker.io/ametslortek/mlops-labs-api:latest)
API_URL=<api-url> uv run modal deploy gui_app.py
```

GitHub Actions secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `MODAL_TOKEN_ID`,
`MODAL_TOKEN_SECRET`, `BACKEND_API_URL`.

## Checks

```bash
make all
```

`format`, `format-check`, `lint`, `typecheck` and `test` are also available individually.
