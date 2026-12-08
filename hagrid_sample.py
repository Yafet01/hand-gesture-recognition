"""Turn HaGRID's hand landmarks (other people's hands) into this project's features.

    python hagrid_sample.py path/to/annotations.zip

annotations.zip (719 MB) is linked from https://github.com/hukenovs/hagrid; photos are not needed.
Writes model/hagrid/train.csv.gz, model/hagrid/test.csv.gz (other people) and tests/new_people.csv.
The outputs are adapted from HaGRID and stay under its license: see model/hagrid/LICENSE.md.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# HaGRID gesture -> class in keypoint_classifier_label.csv: Open, Close, Point, OK, Thumbs up, Thumbs down, Victory
SOURCES = {"palm": 0, "stop": 0, "fist": 1, "one": 2, "ok": 3, "like": 5, "dislike": 6, "peace": 7}
REST = 4  # HaGRID "no_gesture": any hand not signing
CLASSES = 8
PER_CLASS = {"train": 7000, "test": 2500}


def sample(z, split, rng):
    hands = []  # (class, person, 21 landmarks as fractions of the photo)
    for gesture in [*SOURCES, "no_gesture"]:
        for v in json.load(z.open(f"annotations/{split}/{gesture}.json")).values():
            for label, lm in zip(v["labels"], v["hand_landmarks"]):
                if len(lm) != 21:
                    continue
                if label == "no_gesture":
                    hands.append((REST, v["user_id"], lm))
                elif label == gesture:
                    hands.append((SOURCES[gesture], v["user_id"], lm))
    y = np.array([h[0] for h in hands])
    person = np.array([h[1] for h in hands])
    p = np.array([h[2] for h in hands], dtype="float32")

    # the photos are 3:4 or 4:3 and the size is not given: tell from how long each person's palms look
    length, width = p[:, 9] - p[:, 0], p[:, 17] - p[:, 5]
    upright = (np.abs(length[:, 1]) > np.abs(length[:, 0])) & (y != REST)
    ratio = np.log2(np.abs(length[:, 1]) / (np.linalg.norm(width, axis=1) + 1e-9) + 1e-9)
    order = np.argsort(person[upright])
    ids, start = np.unique(person[upright][order], return_index=True)
    typical = {i: np.median(g) for i, g in zip(ids, np.split(ratio[upright][order], start[1:]))}
    portrait = np.array([typical.get(i, 0) < 0.55 for i in person])

    keep = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:PER_CLASS[split]] for k in range(CLASSES)])
    size = np.where(portrait[keep, None], [3.0, 4.0], [4.0, 3.0])
    q = p[keep] * size[:, None, :]
    q = (q - q[:, :1]).reshape(len(keep), -1)  # relative to the wrist, scaled to [-1, 1], as in the app
    q /= np.maximum(np.abs(q).max(1, keepdims=True), 1e-9)
    return np.column_stack([y[keep], q])


def main():
    out = ROOT / "model" / "hagrid"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    with zipfile.ZipFile(sys.argv[1]) as z:
        for split in PER_CLASS:
            rows = sample(z, split, rng)
            np.savetxt(out / f"{split}.csv.gz", rows, fmt=["%d"] + ["%.3g"] * 42, delimiter=",")
            print(split, np.bincount(rows[:, 0].astype(int)).tolist())
            if split == "test":  # a small set for tests/parity.mjs
                np.savetxt(ROOT / "tests" / "new_people.csv", rows[::10], fmt=["%d"] + ["%.3g"] * 42, delimiter=",")


if __name__ == "__main__":
    main()
