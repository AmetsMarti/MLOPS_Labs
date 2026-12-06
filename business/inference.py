import json
import os
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime as ort
from PIL.Image import Image as ImageType

from business.preprocessing import preprocess_image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "model"))
MODEL_FILENAME = "model.onnx"
LABELS_FILENAME = "class_labels.json"
METADATA_FILENAME = "metadata.json"
DEFAULT_INTRA_OP_NUM_THREADS = 2


class ModelNotTrainedError(RuntimeError):
    pass


class PetClassifier:
    def __init__(
        self,
        session: ort.InferenceSession,
        class_names: list[str],
        metadata: dict[str, object] | None = None,
    ) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty")
        self.session = session
        self.class_names = class_names
        self.metadata = metadata or {}
        self.input_name = session.get_inputs()[0].name

    def predict(self, image: ImageType) -> str:
        tensor = preprocess_image(image)
        outputs = self.session.run(None, {self.input_name: tensor})
        logits = np.asarray(outputs[0])
        index = int(logits[0].argmax())
        return self.class_names[index]


class UnavailableClassifier:
    metadata: dict[str, object] | None = None

    def predict(self, image: ImageType) -> str:
        raise ModelNotTrainedError(
            "No trained model available. Run the training and selection steps first."
        )


Classifier = PetClassifier | UnavailableClassifier


def _intra_op_num_threads() -> int:
    raw_value = os.environ.get(
        "ORT_INTRA_OP_THREADS", str(DEFAULT_INTRA_OP_NUM_THREADS)
    )
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError("ORT_INTRA_OP_THREADS must be an integer") from exc
    if value < 1:
        raise ValueError("ORT_INTRA_OP_THREADS must be at least 1")
    return value


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = _intra_op_num_threads()
    return options


def _load_metadata(model_dir: Path) -> dict[str, object]:
    metadata_path = model_dir / METADATA_FILENAME
    if not metadata_path.is_file():
        return {}
    payload = json.loads(metadata_path.read_text())
    return cast(dict[str, object], payload) if isinstance(payload, dict) else {}


def load_classifier(model_dir: Path = MODEL_DIR) -> Classifier:
    model_path = model_dir / MODEL_FILENAME
    labels_path = model_dir / LABELS_FILENAME
    if not model_path.is_file() or not labels_path.is_file():
        return UnavailableClassifier()

    payload = json.loads(labels_path.read_text())
    class_names = [str(name) for name in payload["classes"]]
    metadata = _load_metadata(model_dir)
    session = ort.InferenceSession(
        str(model_path),
        sess_options=_session_options(),
        providers=["CPUExecutionProvider"],
    )
    return PetClassifier(session, class_names, metadata)
