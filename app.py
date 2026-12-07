"""Gesture to text: show hand signs to the webcam and they are typed as a message.

python app.py [--device 0] [--phrases phrases.json]
"""
import argparse
import csv
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import cv2 as cv
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from gesture_text import drawing
from gesture_text.classifiers import MODEL_DIR, finger_motion_classifier, hand_sign_classifier
from gesture_text.composer import Composer
from gesture_text.landmarks import bounding_box, hand_shape_features, motion_features, to_pixels

TRAIL = 16  # fingertip positions the motion classifier reads
POINT = "Point"  # the hand sign whose fingertip is tracked for motion
INDEX_TIP = 8
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", type=int, default=0, help="camera index")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--phrases", type=Path, default=Path(__file__).with_name("phrases.json"))
    p.add_argument("--min-confidence", type=float, default=0.8, help="ignore predictions below this")
    p.add_argument("--hold", type=int, default=12, help="frames a gesture must be held to type")
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--landmarker", type=Path, default=MODEL_DIR / "hand_landmarker.task",
                   help="MediaPipe hand landmark model; downloaded here on first run")
    return p.parse_args()


def hand_landmarker(path: Path, max_hands: int) -> HandLandmarker:
    if not path.exists():
        print(f"Downloading the MediaPipe hand model (about 8 MB) to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LANDMARKER_URL, path)
    return HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), running_mode=RunningMode.VIDEO, num_hands=max_hands,
        min_hand_detection_confidence=0.7, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))


def record(kind: str, class_id: int, features: list[float]):
    """Append a labelled sample to the training data, for retraining with train.py."""
    path = MODEL_DIR / ("keypoint_classifier/keypoint.csv" if kind == "hand sign" else "point_history_classifier/point_history.csv")
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([class_id, *features])


def main():
    args = parse_args()
    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.device}. Try --device 1.")

    hands = hand_landmarker(args.landmarker, args.max_hands)
    start = time.perf_counter()
    signs, motions = hand_sign_classifier(), finger_motion_classifier()
    composer = Composer.from_file(args.phrases, hold=args.hold, min_confidence=args.min_confidence)

    trail = deque(maxlen=TRAIL)
    motion_votes = deque(maxlen=TRAIL)
    recording, class_id = None, None
    last = time.perf_counter()
    fps = 0.0

    while True:
        key = cv.waitKey(10) & 0xFF
        if key == 27:  # Esc
            break
        if key in (8, 127):
            composer.backspace()
        elif key in (ord("c"), ord("C")):
            composer.clear()
        elif key in (ord("k"), ord("K")):
            recording, class_id = "hand sign", None
        elif key in (ord("h"), ord("H")):
            recording, class_id = "finger motion", None
        elif key in (ord("n"), ord("N")):
            recording, class_id = None, None
        elif ord("0") <= key <= ord("9"):
            class_id = key - ord("0")

        ok, frame = cap.read()
        if not ok:
            break
        frame = cv.flip(frame, 1)  # mirror, so moving right moves right on screen
        h, w = frame.shape[:2]
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        result = hands.detect_for_video(rgb, int((time.perf_counter() - start) * 1000))

        typed_label, typed_conf, pointing = None, 0.0, False
        for i, lm in enumerate(result.hand_landmarks):
            pts = to_pixels(lm, w, h)
            shape = hand_shape_features(pts)
            sign = signs(shape)
            if i == 0:  # the first hand drives typing and motion
                typed_label, typed_conf = sign.label, sign.confidence
                pointing = sign.label == POINT
                trail.append(pts[INDEX_TIP].tolist() if pointing else [0, 0])
                if recording == "hand sign" and class_id is not None:
                    record(recording, class_id, shape)
            drawing.skeleton(frame, pts)
            steady = i == 0 and composer.leading() == sign.label
            drawing.hand_label(frame, bounding_box(pts), sign.label, sign.confidence, steady)
        if not result.hand_landmarks:
            trail.append([0, 0])

        motion = motion_features(list(trail), w, h)
        if len(trail) == TRAIL:
            m = motions(motion)
            motion_votes.append(m.label if m.confidence >= 0.5 else motions.labels[0])
            if recording == "finger motion" and class_id is not None:
                record(recording, class_id, motion)
        if pointing and motion_votes:
            typed_label = f"{POINT}:{Counter(motion_votes).most_common(1)[0][0]}"
            typed_label = typed_label if typed_label in composer.phrases else POINT

        composer.update(typed_label, typed_conf)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        leading = composer.leading()
        drawing.trail(frame, trail)
        drawing.status(frame, fps, recording, class_id)
        drawing.help_line(frame)
        drawing.message_bar(frame, composer.message, leading, composer.progress(), composer.phrases.get(leading or ""))
        cv.imshow("Gesture to text", frame)

    cap.release()
    hands.close()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
