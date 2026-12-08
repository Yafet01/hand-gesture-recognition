import numpy as np

from gesture_text.composer import Composer
from gesture_text.landmarks import hand_shape_features, motion_features


def test_hand_shape_ignores_position_and_size():
    rng = np.random.default_rng(0)
    pts = rng.integers(0, 300, size=(21, 2))
    moved_and_scaled = pts * 2 + [140, 60]
    assert np.allclose(hand_shape_features(pts), hand_shape_features(moved_and_scaled))
    f = hand_shape_features(pts)
    assert len(f) == 42 and f[:2] == [0, 0] and max(map(abs, f)) == 1


def test_hand_shape_matches_original_preprocessing():
    pts = np.array([[10, 20], [13, 24], [7, 20]] + [[10, 20]] * 18)
    # wrist-relative: (0,0), (3,4), (-3,0) ... scaled by the largest absolute value, 4
    assert hand_shape_features(pts)[:6] == [0, 0, 0.75, 1, -0.75, 0]


def test_motion_is_relative_to_first_point():
    assert motion_features([[100, 50], [196, 98]], 960, 480) == [0, 0, 0.1, 0.1]


def run(c, frames):
    return [c.update(label, conf) for label, conf in frames]


def test_types_once_after_hold_and_rearms_on_release():
    c = Composer({"Open": "Hello", "OK": "Okay"}, window=5, hold=4)
    out = run(c, [("Open", 0.9)] * 10)
    assert out.count("Hello") == 1 and out.index("Hello") == 3  # 4th frame, then not again while held
    run(c, [(None, 0)] * 5)
    assert run(c, [("Open", 0.9)] * 4)[-1] == "Hello"
    assert c.message == "Hello Hello"


def test_low_confidence_and_flicker_do_not_type():
    c = Composer({"Open": "Hello"}, window=5, hold=4, min_confidence=0.8)
    assert not any(run(c, [("Open", 0.6)] * 10))
    assert not any(run(c, [("Open", 0.9), ("OK", 0.9)] * 5))


def test_unmapped_gesture_types_nothing_and_editing():
    c = Composer({"Open": "Hello"}, window=3, hold=2)
    assert not any(run(c, [("Neutral", 1)] * 5))
    run(c, [(None, 0)] * 3 + [("Open", 1)] * 2)
    c.backspace()
    assert c.message == ""


def test_flicker_while_holding_does_not_retype():
    c = Composer({"Close": "Help"})
    run(c, [("Close" if i % 20 < 13 else "Open", 0.95) for i in range(100)])
    assert c.message == "Help"
