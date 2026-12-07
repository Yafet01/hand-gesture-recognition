"""Retrain the hand-sign classifier from model/keypoint_classifier/keypoint.csv.

python train.py

Holds out a stratified quarter of the samples, trains a small dense network,
prints per-gesture precision and recall, and writes the TensorFlow Lite model
the app loads plus model/keypoint_classifier/report.json.
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from gesture_text.classifiers import MODEL_DIR

SEED = 42
D = MODEL_DIR / "keypoint_classifier"


def main():
    data = np.loadtxt(D / "keypoint.csv", delimiter=",", dtype="float32")
    X, y = data[:, 1:], data[:, 0].astype(int)
    labels = [line.strip().lstrip("﻿") for line in (D / "keypoint_classifier_label.csv").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    n_classes = int(y.max()) + 1
    assert n_classes <= len(labels), f"keypoint.csv has class {y.max()} but only {len(labels)} labels"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)

    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((X.shape[1],)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(20, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # class weights so a gesture with fewer samples (OK has ~350) is not drowned out
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = {i: len(y_tr) / (n_classes * c) for i, c in enumerate(counts) if c}
    model.fit(X_tr, y_tr, validation_split=0.15, epochs=500, batch_size=128, verbose=0, class_weight=weights,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])

    pred = model.predict(X_te, verbose=0).argmax(axis=1)
    names = labels[:n_classes]
    print(classification_report(y_te, pred, target_names=names, digits=3))
    report = classification_report(y_te, pred, target_names=names, output_dict=True)
    report["confusion_matrix"] = confusion_matrix(y_te, pred).tolist()
    report["test_samples"] = int(len(y_te))
    (D / "report.json").write_text(json.dumps(report, indent=2))

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    (D / "keypoint_classifier.tflite").write_bytes(converter.convert())
    print(f"wrote {D / 'keypoint_classifier.tflite'} and report.json")


if __name__ == "__main__":
    main()
