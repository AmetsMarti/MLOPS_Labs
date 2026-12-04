import os
from datetime import datetime
from pathlib import Path

import click
import mlflow

from training.config import (
    DATA_DIR,
    DATASET_NAME,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    EXPERIMENT_NAME,
    IMAGE_SIZE,
    MODEL_NAME,
    VAL_FRACTION,
)
from training.engine import History
from training.model import SUPPORTED_ARCHITECTURES, count_trainable_parameters
from training.pipeline import TrainingConfig, train_model


def make_epoch_callback(epochs: int):
    def callback(epoch: int, history: History) -> None:
        metrics = {name: values[-1] for name, values in history.items()}
        mlflow.log_metrics(metrics, step=epoch)
        click.echo(
            f"epoch {epoch + 1}/{epochs} "
            f"train_loss={metrics['train_loss']:.4f} "
            f"train_acc={metrics['train_accuracy']:.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_acc={metrics['val_accuracy']:.4f}"
        )

    return callback


@click.command()
@click.option(
    "--architecture",
    type=click.Choice(SUPPORTED_ARCHITECTURES),
    default="mobilenet_v2",
    show_default=True,
)
@click.option("--epochs", type=click.IntRange(min=1), default=3, show_default=True)
@click.option("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, show_default=True)
@click.option("--learning-rate", type=float, default=1e-3, show_default=True)
@click.option("--seed", type=int, default=DEFAULT_SEED, show_default=True)
@click.option("--num-workers", type=int, default=DEFAULT_NUM_WORKERS, show_default=True)
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path),
    default=DATA_DIR,
    show_default=True,
)
@click.option("--pretrained/--no-pretrained", default=True, show_default=True)
def train(
    architecture: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    num_workers: int,
    data_dir: Path,
    pretrained: bool,
) -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    training_config = TrainingConfig(
        architecture=architecture,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=epochs,
        seed=seed,
        num_workers=num_workers,
        pretrained=pretrained,
        data_dir=data_dir,
    )

    run_name = (
        f"{architecture}-bs{batch_size}-lr{learning_rate}-seed{seed}"
        f"-{datetime.now():%Y%m%d-%H%M%S}"
    )

    click.echo(f"tracking uri: {tracking_uri}")
    click.echo(f"run name: {run_name}")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "architecture": architecture,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seed": seed,
                "pretrained": pretrained,
                "dataset": DATASET_NAME,
                "image_size": IMAGE_SIZE,
                "val_fraction": VAL_FRACTION,
                "optimizer": "adam",
                "loss": "cross_entropy",
            }
        )

        result = train_model(
            training_config,
            epoch_callback=make_epoch_callback(epochs),
        )

        mlflow.log_params(
            {
                "num_classes": len(result.class_names),
                "trainable_parameters": count_trainable_parameters(result.model),
                "device": str(result.device),
            }
        )
        mlflow.log_dict({"classes": result.class_names}, "class_labels.json")

        mlflow.pytorch.log_model(
            result.model.to("cpu"),
            name="model",
            registered_model_name=MODEL_NAME,
            serialization_format="pickle",
        )

    click.echo(f"device: {result.device}")
    click.echo(f"classes: {len(result.class_names)}")
    click.echo(
        f"trainable parameters: {count_trainable_parameters(result.model)}"
    )
    click.echo(f"best val_accuracy: {max(result.history['val_accuracy']):.4f}")


if __name__ == "__main__":
    train()
