"""TensorFlow Lite classifiers that return a label and how confident they are."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # the small runtime if installed, otherwise full TensorFlow
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


@dataclass
class Prediction:
    index: int
    label: str
    confidence: float


class Classifier:
    def __init__(self, model_path: Path, labels_path: Path):
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=1)
        self.interpreter.allocate_tensors()
        self._in = self.interpreter.get_input_details()[0]["index"]
        self._out = self.interpreter.get_output_details()[0]["index"]
        with open(labels_path, encoding="utf-8-sig") as f:
            self.labels = [row[0] for row in csv.reader(f) if row]

    def probabilities(self, features: list[float]) -> np.ndarray:
        self.interpreter.set_tensor(self._in, np.array([features], dtype=np.float32))
        self.interpreter.invoke()
        return np.squeeze(self.interpreter.get_tensor(self._out))

    def __call__(self, features: list[float]) -> Prediction:
        p = self.probabilities(features)
        i = int(np.argmax(p))
        return Prediction(i, self.labels[i], float(p[i]))


def hand_sign_classifier() -> Classifier:
    d = MODEL_DIR / "keypoint_classifier"
    return Classifier(d / "keypoint_classifier.tflite", d / "keypoint_classifier_label.csv")


def finger_motion_classifier() -> Classifier:
    d = MODEL_DIR / "point_history_classifier"
    return Classifier(d / "point_history_classifier.tflite", d / "point_history_classifier_label.csv")
