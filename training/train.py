import os
from pathlib import Path

import click
import mlflow
import torch

from training.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    EXPERIMENT_NAME,
    MODEL_NAME,
)
from training.data import build_dataloaders
from training.engine import History, fit
from training.model import (
    SUPPORTED_ARCHITECTURES,
    count_trainable_parameters,
    create_model,
)


def show_epoch(epochs: int):
    def callback(epoch: int, history: History) -> None:
        click.echo(
            f"epoch {epoch + 1}/{epochs} "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"train_acc={history['train_accuracy'][-1]:.4f} "
            f"val_loss={history['val_loss'][-1]:.4f} "
            f"val_acc={history['val_accuracy'][-1]:.4f}"
        )

    return callback


@click.command()
@click.option(
    "--architecture",
    type=click.Choice(SUPPORTED_ARCHITECTURES),
    default="mobilenet_v2",
    show_default=True,
)
@click.option("--epochs", type=int, default=3, show_default=True)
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
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _, class_names = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    model = create_model(architecture, len(class_names), pretrained).to(device)

    click.echo(f"tracking uri: {tracking_uri}")
    click.echo(f"device: {device}")
    click.echo(f"classes: {len(class_names)}")
    click.echo(f"trainable parameters: {count_trainable_parameters(model)}")

    with mlflow.start_run():
        mlflow.log_dict({"classes": class_names}, "class_labels.json")

        history = fit(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            device=device,
            epoch_callback=show_epoch(epochs),
        )

        mlflow.pytorch.log_model(
            model.to("cpu"),
            name="model",
            registered_model_name=MODEL_NAME + "_"+architecture,
            serialization_format="pickle",
        )

    click.echo(f"best val_accuracy: {max(history['val_accuracy']):.4f}")


if __name__ == "__main__":
    train()
