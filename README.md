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

## Lab 3: Oxford-IIIT Pet classifier

The classifier uses a torchvision transfer-learning model, MLflow tracking and
registry, Optuna hyperparameter search and ONNX inference.

### MLflow server on Modal

```bash
make mlflow-deploy
```

Set `MLFLOW_TRACKING_URI` in `.env` to the URL printed by Modal.

### Training and model selection

```bash
for arch in mobilenet_v2 mobilenet_v3_small resnet18 efficientnet_b0; do
  uv run --env-file .env --group train python -m training.train --architecture $arch --epochs 3
done
uv run --env-file .env --group train python -m training.search --n-trials 10 --epochs 3 --final-epochs 10
uv run --env-file .env --group train python -m training.select
```

`training.train` registers one baseline version per architecture and
`training.search` registers the retrained best configuration of the study.
`training.select` compares every registered version by validation accuracy
(ties are broken by validation loss), logs the comparison as `model_selection.json`, writes `model/model.onnx`,
`model/class_labels.json` and `model/metadata.json`, and sets the `champion`
alias on the best version.

The backbone is frozen and its BatchNorm layers stay in evaluation mode during
training, so only the new classification head changes.

In the MLflow UI, enable **Show nested runs** to see each Optuna trial under the
study run. The parent run stores `search_space.json` and `trials.csv`; each child
run stores its per-epoch metrics and `class_labels.json`.

### Inference

The API loads `model/model.onnx` once at startup when the artifact is available.
Without a trained model, the service still starts and `/predict` returns `503`
until the training and selection steps are run. The Docker image copies `model/`
and does not install torch or MLflow. When `model/metadata.json` exists,
`/health` also returns the selected model metadata (version, run ID and metrics).
ONNX Runtime intra-op threads default to 2 and can be changed with
`ORT_INTRA_OP_THREADS`.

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

The image can be built and deployed without a trained model. Run the training
and selection steps when you want `/predict` to return real predictions.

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
