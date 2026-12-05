import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL.Image import Image as ImageType

from business.preprocessing import preprocess_image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "model"))
MODEL_FILENAME = "model.onnx"
LABELS_FILENAME = "class_labels.json"


class PetClassifier:
    def __init__(self, session: ort.InferenceSession, class_names: list[str]) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty")
        self.session = session
        self.class_names = class_names
        self.input_name = session.get_inputs()[0].name

    def predict(self, image: ImageType) -> str:
        tensor = preprocess_image(image)
        outputs = self.session.run(None, {self.input_name: tensor})
        logits = np.asarray(outputs[0])
        index = int(logits[0].argmax())
        return self.class_names[index]


def load_classifier(model_dir: Path = MODEL_DIR) -> PetClassifier:
    model_path = model_dir / MODEL_FILENAME
    labels_path = model_dir / LABELS_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"Class labels not found: {labels_path}")

    payload = json.loads(labels_path.read_text())
    class_names = [str(name) for name in payload["classes"]]
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return PetClassifier(session, class_names)
