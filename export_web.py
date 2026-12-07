"""Export both classifiers and the phrases for the browser version in docs/.

Run after train.py:  python export_web.py
Writes docs/models.json, docs/phrases.json, docs/parity.json (cases the JavaScript
must reproduce, checked by tests/parity.mjs) and docs/signs.csv (the hand-sign samples,
rounded, which the page retrains on when someone adds their own signs).
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from gesture_text.classifiers import Classifier, MODEL_DIR

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
MODELS = {
    "sign": ("keypoint_classifier", "keypoint.csv", 42),
    "motion": ("point_history_classifier", "point_history.csv", 32),
}


def layers(clf: Classifier) -> list[dict]:
    """The dense layers in order, as weight matrices [out][in] and biases."""
    it = clf.interpreter
    by_name = {d["name"]: d for d in it.get_tensor_details()}
    out = []
    for name in ("dense", "dense_1", "dense_2"):
        w = next(d for n, d in by_name.items() if n == f"sequential/{name}/MatMul")
        b = next(d for n, d in by_name.items() if n.startswith(f"sequential/{name}/BiasAdd/ReadVariableOp"))
        out.append({"w": it.get_tensor(w["index"]).round(7).tolist(), "b": it.get_tensor(b["index"]).round(7).tolist()})
    return out


def main():
    DOCS.mkdir(exist_ok=True)
    models, parity = {}, {}
    rng = np.random.default_rng(0)
    for key, (folder, data, n) in MODELS.items():
        d = MODEL_DIR / folder
        clf = Classifier(d / f"{folder}.tflite", d / f"{folder}_label.csv")
        models[key] = {"labels": clf.labels, "layers": layers(clf)}
        rows = np.loadtxt(d / data, delimiter=",", dtype="float32", usecols=range(1, n + 1))
        cases = rows[rng.choice(len(rows), 60, replace=False)]
        parity[key] = [{"x": x.tolist(), "p": clf.probabilities(list(x)).tolist()} for x in cases]
    (DOCS / "models.json").write_text(json.dumps(models, separators=(",", ":")), encoding="utf-8")
    (DOCS / "parity.json").write_text(json.dumps(parity, separators=(",", ":")), encoding="utf-8")
    shutil.copy(ROOT / "phrases.json", DOCS / "phrases.json")
    signs = np.loadtxt(MODEL_DIR / "keypoint_classifier" / "keypoint.csv", delimiter=",", dtype="float32")
    np.savetxt(DOCS / "signs.csv", signs, fmt=["%d"] + ["%.3g"] * (signs.shape[1] - 1), delimiter=",")
    print("wrote", ", ".join(p.name for p in sorted(DOCS.glob("*.json"))))


if __name__ == "__main__":
    main()
