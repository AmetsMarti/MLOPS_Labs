import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_data_dir = Path(os.environ.get("MLOPS_DATA_DIR", "data"))
DATA_DIR = _data_dir if _data_dir.is_absolute() else REPO_ROOT / _data_dir
IMAGE_SIZE = 224
DATASET_NAME = "Oxford-IIIT Pet"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_SEED = 42
VAL_FRACTION = 0.2
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 0
EXPERIMENT_NAME = "oxford-pets"
MODEL_NAME = "pet-classifier"
