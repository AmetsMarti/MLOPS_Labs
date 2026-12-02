# MLOps Labs

[![CI](https://github.com/AmetsMarti/MLOPS_Labs/actions/workflows/CI.yml/badge.svg)](https://github.com/AmetsMarti/MLOPS_Labs/actions/workflows/CI.yml)

Image classifier project (Lab 1): business logic, CLI and FastAPI API. Python 3.13 and uv.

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

## Checks

```bash
make all
```

`format`, `format-check`, `lint`, `typecheck` and `test` are also available individually.
