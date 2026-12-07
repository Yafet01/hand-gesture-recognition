"""Turn MediaPipe hand landmarks into the feature vectors the classifiers expect.

Pure functions on plain lists and arrays, so they can be tested without a camera.
"""
import numpy as np

N_LANDMARKS = 21


def to_pixels(hand_landmarks, width: int, height: int) -> np.ndarray:
    """MediaPipe's 21 normalised landmarks (x, y in 0..1) -> (21, 2) integer pixel coordinates, clamped to the frame."""
    pts = np.array([[lm.x * width, lm.y * height] for lm in hand_landmarks])
    return np.clip(pts, 0, [width - 1, height - 1]).astype(int)


def bounding_box(points: np.ndarray, pad: int = 8) -> tuple[int, int, int, int]:
    x0, y0 = points.min(axis=0) - pad
    x1, y1 = points.max(axis=0) + pad
    return int(x0), int(y0), int(x1), int(y1)


def hand_shape_features(points: np.ndarray) -> list[float]:
    """Hand-sign features: landmarks relative to the wrist, flattened, scaled to [-1, 1].

    Independent of where the hand is on screen and how close it is to the camera.
    Matches the preprocessing the training data in model/keypoint_classifier was logged with.
    """
    rel = (np.asarray(points, dtype=float) - points[0]).ravel()
    scale = np.abs(rel).max()
    return (rel / scale if scale else rel).tolist()


def motion_features(trail: list, width: int, height: int) -> list[float]:
    """Finger-motion features: a fingertip trail relative to its first point, scaled by the frame size."""
    t = np.asarray(trail, dtype=float)
    if t.size == 0:
        return []
    return ((t - t[0]) / [width, height]).ravel().tolist()
