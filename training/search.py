from dataclasses import dataclass
from pathlib import Path

import mlflow
import optuna

from training.config import (
    DATA_DIR,
    DATASET_NAME,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
)
from training.engine import History
from training.model import SUPPORTED_ARCHITECTURES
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

    mlflow.start_run(nested=True, run_name=f"trial-{trial.number}")
    try:
        mlflow.log_params(
            {
                **params,
                "epochs": config.epochs,
                "seed": config.seed,
                "pretrained": config.pretrained,
                "dataset": DATASET_NAME,
            }
        )

        def epoch_callback(epoch: int, history: History) -> None:
            log_epoch(epoch, history)
            trial.report(history["val_accuracy"][-1], step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train_model(training_config, epoch_callback=epoch_callback)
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
