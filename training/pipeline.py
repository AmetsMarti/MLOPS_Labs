from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from training.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
)
from training.data import build_dataloaders
from training.engine import EpochCallback, History, fit
from training.model import create_model


@dataclass(frozen=True)
class TrainingConfig:
    architecture: str = "mobilenet_v2"
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = 1e-3
    epochs: int = 3
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    pretrained: bool = True
    data_dir: Path = DATA_DIR


@dataclass
class TrainingResult:
    model: nn.Module
    history: History
    class_names: list[str]
    device: torch.device


def train_model(
    config: TrainingConfig,
    epoch_callback: EpochCallback | None = None,
) -> TrainingResult:
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _, class_names = build_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    model = create_model(config.architecture, len(class_names), config.pretrained).to(
        device
    )

    history = fit(
        model,
        train_loader,
        val_loader,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        device=device,
        epoch_callback=epoch_callback,
    )
    return TrainingResult(
        model=model,
        history=history,
        class_names=class_names,
        device=device,
    )
