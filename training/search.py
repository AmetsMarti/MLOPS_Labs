import os
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import click
import mlflow
import optuna

from training.config import (
    DATA_DIR,
    DATASET_NAME,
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

BATCH_SIZES = (16, 32, 64, 128)
LEARNING_RATE_LOW = 1e-5
LEARNING_RATE_HIGH = 1e-2
STUDY_NAME = "pet-classifier-search"


@dataclass(frozen=True)
class StudyConfig:
    data_dir: Path = DATA_DIR
    n_trials: int = 10
    epochs: int = 3
    final_epochs: int = 10
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    pretrained: bool = True
    study_name: str = STUDY_NAME


def make_training_config(
    params: dict[str, object], config: StudyConfig, epochs: int
) -> TrainingConfig:
    return TrainingConfig(
        architecture=str(params["architecture"]),
        batch_size=int(params["batch_size"]),
        learning_rate=float(params["learning_rate"]),
        epochs=epochs,
        seed=config.seed,
        num_workers=config.num_workers,
        pretrained=config.pretrained,
        data_dir=config.data_dir,
    )


def log_epoch(epoch: int, history: History) -> None:
    metrics = {name: values[-1] for name, values in history.items()}
    mlflow.log_metrics(metrics, step=epoch)


def nested_run_name(prefix: str) -> str:
    parent = mlflow.active_run()
    suffix = parent.info.run_id[:8] if parent is not None else "run"
    return f"{prefix}-{suffix}"


def objective(trial: optuna.Trial, config: StudyConfig) -> float:
    params = {
        "architecture": trial.suggest_categorical(
            "architecture", list(SUPPORTED_ARCHITECTURES)
        ),
        "batch_size": trial.suggest_categorical("batch_size", list(BATCH_SIZES)),
        "learning_rate": trial.suggest_float(
            "learning_rate", LEARNING_RATE_LOW, LEARNING_RATE_HIGH, log=True
        ),
    }
    training_config = make_training_config(params, config, config.epochs)

    mlflow.start_run(
        nested=True,
        run_name=nested_run_name(f"trial-{trial.number}"),
    )
    try:
        mlflow.log_params(
            {
                **params,
                "epochs": config.epochs,
                "seed": config.seed,
                "pretrained": config.pretrained,
                "dataset": DATASET_NAME,
                "image_size": IMAGE_SIZE,
                "val_fraction": VAL_FRACTION,
                "optimizer": "adam",
                "loss": "cross_entropy",
            }
        )

        def epoch_callback(epoch: int, history: History) -> None:
            log_epoch(epoch, history)
            trial.report(history["val_accuracy"][-1], step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train_model(training_config, epoch_callback=epoch_callback)
        mlflow.log_params(
            {
                "num_classes": len(result.class_names),
                "trainable_parameters": count_trainable_parameters(result.model),
                "device": str(result.device),
            }
        )
        mlflow.log_dict({"classes": result.class_names}, "class_labels.json")
    except optuna.TrialPruned:
        mlflow.set_tag("pruned", True)
        mlflow.end_run(status="KILLED")
        raise
    except BaseException:
        mlflow.end_run(status="FAILED")
        raise
    else:
        mlflow.end_run()

    return result.history["val_accuracy"][-1]


def train_best(study: optuna.Study, config: StudyConfig) -> None:
    params = study.best_params
    training_config = make_training_config(params, config, config.final_epochs)

    with mlflow.start_run(
        nested=True,
        run_name=nested_run_name("best-retrain"),
    ):
        mlflow.log_params(
            {
                **params,
                "epochs": config.final_epochs,
                "seed": config.seed,
                "pretrained": config.pretrained,
                "dataset": DATASET_NAME,
                "image_size": IMAGE_SIZE,
                "val_fraction": VAL_FRACTION,
                "optimizer": "adam",
                "loss": "cross_entropy",
            }
        )

        result = train_model(training_config, epoch_callback=log_epoch)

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


def run_study(config: StudyConfig) -> optuna.Study:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    sampler = optuna.samplers.TPESampler(seed=config.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    study = optuna.create_study(
        study_name=config.study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    run_name = f"{config.study_name}-{datetime.now():%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "n_trials": config.n_trials,
                "epochs": config.epochs,
                "final_epochs": config.final_epochs,
                "seed": config.seed,
                "num_workers": config.num_workers,
                "pretrained": config.pretrained,
                "dataset": DATASET_NAME,
                "image_size": IMAGE_SIZE,
                "val_fraction": VAL_FRACTION,
                "optimizer": "adam",
                "loss": "cross_entropy",
                "sampler": "TPESampler",
                "pruner": "MedianPruner",
            }
        )
        mlflow.log_dict(
            {
                "architecture": list(SUPPORTED_ARCHITECTURES),
                "batch_size": list(BATCH_SIZES),
                "learning_rate": {
                    "low": LEARNING_RATE_LOW,
                    "high": LEARNING_RATE_HIGH,
                    "log": True,
                },
            },
            "search_space.json",
        )

        study.optimize(partial(objective, config=config), n_trials=config.n_trials)

        mlflow.log_params(
            {f"best_{key}": value for key, value in study.best_params.items()}
        )
        mlflow.log_metric("best_val_accuracy", study.best_value)
        mlflow.log_text(study.trials_dataframe().to_csv(index=False), "trials.csv")

        train_best(study, config)

    return study


@click.command()
@click.option("--n-trials", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--epochs", type=click.IntRange(min=1), default=3, show_default=True)
@click.option(
    "--final-epochs", type=click.IntRange(min=1), default=10, show_default=True
)
@click.option("--seed", type=int, default=DEFAULT_SEED, show_default=True)
@click.option("--num-workers", type=int, default=DEFAULT_NUM_WORKERS, show_default=True)
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path),
    default=DATA_DIR,
    show_default=True,
)
@click.option("--pretrained/--no-pretrained", default=True, show_default=True)
@click.option("--study-name", default=STUDY_NAME, show_default=True)
def main(
    n_trials: int,
    epochs: int,
    final_epochs: int,
    seed: int,
    num_workers: int,
    data_dir: Path,
    pretrained: bool,
    study_name: str,
) -> None:
    if final_epochs < epochs:
        raise click.UsageError("--final-epochs must be >= --epochs")

    config = StudyConfig(
        data_dir=data_dir,
        n_trials=n_trials,
        epochs=epochs,
        final_epochs=final_epochs,
        seed=seed,
        num_workers=num_workers,
        pretrained=pretrained,
        study_name=study_name,
    )
    study = run_study(config)
    click.echo(f"best params: {study.best_params}")
    click.echo(f"best val_accuracy: {study.best_value:.4f}")


if __name__ == "__main__":
    main()
