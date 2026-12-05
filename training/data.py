from pathlib import Path

from torch import Generator
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

from training.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    IMAGE_SIZE,
    VAL_FRACTION,
)


def build_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
        ]
    )


def load_datasets(
    data_dir: Path = DATA_DIR,
    val_fraction: float = VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> tuple[Subset, Subset, Dataset, list[str]]:
    transform = build_transform()
    trainval = OxfordIIITPet(
        root=data_dir, split="trainval", download=True, transform=transform
    )
    test = OxfordIIITPet(
        root=data_dir, split="test", download=True, transform=transform
    )

    train_size = int((1 - val_fraction) * len(trainval))
    val_size = len(trainval) - train_size
    generator = Generator().manual_seed(seed)
    train_set, val_set = random_split(
        trainval, [train_size, val_size], generator=generator
    )
    return train_set, val_set, test, list(trainval.classes)


def build_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    val_fraction: float = VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    train_set, val_set, test_set, class_names = load_datasets(
        data_dir=data_dir, val_fraction=val_fraction, seed=seed
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader, class_names


def build_test_loader(
    data_dir: Path = DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, list[str]]:
    _, _, test_set, class_names = load_datasets(data_dir=data_dir, seed=seed)
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return test_loader, class_names


def main() -> None:
    train_loader, val_loader, test_loader, class_names = build_dataloaders()
    images, labels = next(iter(train_loader))
    print(f"classes: {len(class_names)}")
    print(
        f"train: {len(train_loader.dataset)} "
        f"val: {len(val_loader.dataset)} "
        f"test: {len(test_loader.dataset)}"
    )
    print(f"batch: {tuple(images.shape)} labels: {tuple(labels.shape)}")
    print(f"pixel range: [{images.min().item():.3f}, {images.max().item():.3f}]")


if __name__ == "__main__":
    main()
