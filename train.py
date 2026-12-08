"""Retrain the hand-sign classifier.

    python train.py

Learns from model/keypoint_classifier/keypoint.csv (the project's own recordings) and
model/hagrid/train.csv.gz (many other people, see hagrid_sample.py). Prints the score on held-out
recordings and on people it never saw, and writes the TensorFlow Lite model the app loads plus
model/keypoint_classifier/report.json.
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from gesture_text.classifiers import MODEL_DIR

SEED = 42
D = MODEL_DIR / "keypoint_classifier"
HAGRID = MODEL_DIR / "hagrid"
OWN_WEIGHT = 6  # copies of each own recording, so many strangers' hands do not drown them out
SURE = 0.8      # the app only types at this confidence


def mirror(X):
    """The same hand shapes made by the other hand: flip x (features alternate x, y)."""
    return X * np.tile([-1, 1], X.shape[1] // 2).astype("float32")


def augment(X, y, rng, degrees=25):
    """Both hands, each also tilted twice at random, so signs recorded with one hand work with either."""
    def tilt(A):
        p = A.reshape(len(A), -1, 2)
        t = np.radians(rng.uniform(-degrees, degrees, (len(A), 1)))
        x = p[..., 0] * np.cos(t) - p[..., 1] * np.sin(t)
        y_ = p[..., 0] * np.sin(t) + p[..., 1] * np.cos(t)
        out = np.stack([x, y_], -1).reshape(len(A), -1)
        return (out / np.maximum(np.abs(out).max(1, keepdims=True), 1e-9)).astype("float32")

    both = np.concatenate([X, mirror(X)])
    A = np.concatenate([both, tilt(both), tilt(both)])
    b = np.tile(y, 6)
    order = rng.permutation(len(b))  # Keras takes the validation split from the end, so shuffle first
    return A[order], b[order]


def load(path):
    data = np.loadtxt(path, delimiter=",", dtype="float32")
    return data[:, 1:], data[:, 0].astype(int)


def main():
    labels = [line.strip().lstrip("\ufeff") for line in (D / "keypoint_classifier_label.csv").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    n_classes = len(labels)
    X, y = load(D / "keypoint.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    X_hands, y_hands = load(HAGRID / "train.csv.gz")
    X_new, y_new = load(HAGRID / "test.csv.gz")
    assert max(y.max(), y_hands.max()) < n_classes, "a class in the data has no label"

    X_tr = np.concatenate([X_tr] * OWN_WEIGHT + [X_hands])
    y_tr = np.concatenate([y_tr] * OWN_WEIGHT + [y_hands])
    X_tr, y_tr = augment(X_tr, y_tr, np.random.default_rng(SEED))  # training samples only
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((X.shape[1],)),
        tf.keras.layers.Dense(40, activation="relu"),
        tf.keras.layers.Dense(20, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, validation_split=0.1, epochs=80, batch_size=512, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])

    def typed(A):
        """What each frame would type: the class, or -1 when not sure enough."""
        p = model.predict(A, batch_size=4096, verbose=0)
        return np.where(p.max(axis=1) >= SURE, p.argmax(axis=1), -1)

    rest = labels.index("Rest")
    signs = y_new != rest
    new = typed(X_new)
    own = typed(X_te)
    report = {
        "labels": labels,
        "new_people": {
            "right": {name: float((new == k)[y_new == k].mean()) for k, name in enumerate(labels) if k != rest},
            "right_overall": float((new == y_new)[signs].mean()),
            "wrong_sign": float(((new != y_new) & (new != -1) & (new != rest))[signs].mean()),
            "resting_hands_that_type": float(((new != -1) & (new != rest))[~signs].mean()),
            "samples": int(len(y_new)),
        },
        "own_recordings": {"right_overall": float((own == y_te).mean()), "other_hand": float((typed(mirror(X_te)) == y_te).mean()),
                           "samples": int(len(y_te))},
    }
    print(json.dumps(report, indent=2))
    (D / "report.json").write_text(json.dumps(report, indent=2))

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # no quantisation: the model is a few KB, and export_web.py reads the weights as plain floats
    (D / "keypoint_classifier.tflite").write_bytes(converter.convert())
    print(f"wrote {D / 'keypoint_classifier.tflite'} and report.json")


if __name__ == "__main__":
    main()
