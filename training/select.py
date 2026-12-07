import json
import os
from datetime import UTC, datetime
from pathlib import Path

import click
import mlflow
import numpy as np
import onnxruntime as ort
import torch
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient
from torch import nn

from training.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_NAME,
)
from training.data import build_test_loader
from training.engine import evaluate

Candidate = tuple[float, ModelVersion, Run]


def selection_key(candidate: Candidate) -> tuple[float, float]:
    val_accuracy, _, run = candidate
    val_loss = run.data.metrics.get("val_loss", float("inf"))
    return val_accuracy, -val_loss


def collect_candidates(client: MlflowClient) -> list[Candidate]:
    candidates: list[Candidate] = []
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        run = client.get_run(version.run_id)
        val_accuracy = run.data.metrics.get("val_accuracy")
        if val_accuracy is not None:
            candidates.append((val_accuracy, version, run))

    if not candidates:
        raise click.ClickException(
            f"No registered versions of {MODEL_NAME} have a val_accuracy metric"
        )
    return sorted(candidates, key=selection_key, reverse=True)


def describe_candidates(candidates: list[Candidate]) -> list[dict[str, object]]:
    return [
        {
            "version": version.version,
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "architecture": run.data.params.get("architecture"),
            "batch_size": run.data.params.get("batch_size"),
            "learning_rate": run.data.params.get("learning_rate"),
            "epochs": run.data.params.get("epochs"),
            "val_accuracy": val_accuracy,
            "val_loss": run.data.metrics.get("val_loss"),
        }
        for val_accuracy, version, run in candidates
    ]


def load_class_labels(client: MlflowClient, run_id: str) -> list[str]:
    path = client.download_artifacts(run_id, "class_labels.json")
    payload = json.loads(Path(path).read_text())
    return [str(name) for name in payload["classes"]]


def evaluate_test(
    model: nn.Module,
    data_dir: Path,
    batch_size: int,
    num_workers: int,
) -> tuple[float, float, list[str]]:
    test_loader, class_names = build_test_loader(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    test_loss, test_accuracy = evaluate(
        model, test_loader, nn.CrossEntropyLoss(), device
    )
    return test_loss, test_accuracy, class_names


def export_onnx(model: nn.Module, output_path: Path) -> None:
    model.eval()
    model.to("cpu")
    dummy_input = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=18,
        input_names=["input"],
        output_names=["logits"],
        external_data=False,
    )

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_output = session.run(None, {input_name: dummy_input.numpy()})[0]
    with torch.no_grad():
        torch_output = model(dummy_input).numpy()
    np.testing.assert_allclose(onnx_output, torch_output, rtol=1e-4, atol=1e-4)


def write_artifacts(
    model_dir: Path, class_names: list[str], metadata: dict[str, object]
) -> None:
    (model_dir / "class_labels.json").write_text(
        json.dumps({"classes": class_names}, indent=2) + "\n"
    )
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


@click.command()
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    default=Path("model"),
    show_default=True,
)
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path),
    default=DATA_DIR,
    show_default=True,
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=DEFAULT_BATCH_SIZE,
    show_default=True,
)
@click.option(
    "--num-workers",
    type=click.IntRange(min=0),
    default=DEFAULT_NUM_WORKERS,
    show_default=True,
)
@click.option("--alias", default="champion", show_default=True)
def main(
    model_dir: Path,
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    alias: str,
) -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    candidates = collect_candidates(client)
    comparison = describe_candidates(candidates)
    for row in comparison:
        click.echo(
            f"version {row['version']}: {row['architecture']} "
            f"val_accuracy={row['val_accuracy']:.4f} ({row['run_name']})"
        )
    val_accuracy, version, run = candidates[0]
    class_names = load_class_labels(client, run.info.run_id)
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{version.version}")
    test_loss, test_accuracy, dataset_class_names = evaluate_test(
        model, data_dir, batch_size, num_workers
    )
    if dataset_class_names != class_names:
        raise click.ClickException(
            "Dataset class labels do not match the registered model labels"
        )

    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_accuracy})
        mlflow.set_tag("selected_for_export", "true")
        mlflow.log_dict(
            {"selected_version": version.version, "candidates": comparison},
            "model_selection.json",
        )

    model_dir.mkdir(parents=True, exist_ok=True)
    export_onnx(model, model_dir / "model.onnx")

    metadata = {
        "model_name": MODEL_NAME,
        "version": version.version,
        "run_id": run.info.run_id,
        "architecture": run.data.params.get("architecture"),
        "val_accuracy": val_accuracy,
        "compared_versions": [row["version"] for row in comparison],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "num_classes": len(class_names),
        "image_size": IMAGE_SIZE,
        "input_name": "input",
        "output_name": "logits",
        "opset": 18,
        "normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "inside_onnx": True,
        },
        "tracking_uri": tracking_uri,
        "exported_at": datetime.now(UTC).isoformat(),
    }
    write_artifacts(model_dir, class_names, metadata)

    client.set_registered_model_alias(MODEL_NAME, alias, version.version)
    client.set_model_version_tag(
        MODEL_NAME, version.version, "test_accuracy", f"{test_accuracy:.6f}"
    )
    client.set_model_version_tag(MODEL_NAME, version.version, "onnx_exported", "true")

    click.echo(f"selected version: {version.version}")
    click.echo(f"val_accuracy: {val_accuracy:.4f}")
    click.echo(f"test_accuracy: {test_accuracy:.4f}")
    click.echo(f"onnx model: {model_dir / 'model.onnx'}")
    click.echo(f"alias: {alias}")


if __name__ == "__main__":
    main()
