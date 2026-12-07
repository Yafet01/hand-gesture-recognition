"""Everything drawn on the camera frame."""
import cv2 as cv
import numpy as np

# pairs of landmark indices forming the hand skeleton: thumb, four fingers, palm
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
TIPS = {4, 8, 12, 16, 20}

FONT = cv.FONT_HERSHEY_SIMPLEX
INK = (245, 245, 245)
PANEL = (32, 30, 28)
ACCENT = (120, 200, 90)  # BGR green
MUTED = (150, 150, 150)


def skeleton(frame, points):
    for a, b in BONES:
        cv.line(frame, tuple(map(int, points[a])), tuple(map(int, points[b])), PANEL, 5, cv.LINE_AA)
        cv.line(frame, tuple(map(int, points[a])), tuple(map(int, points[b])), INK, 2, cv.LINE_AA)
    for i, (x, y) in enumerate(points):
        cv.circle(frame, (int(x), int(y)), 6 if i in TIPS else 4, ACCENT if i in TIPS else INK, -1, cv.LINE_AA)
        cv.circle(frame, (int(x), int(y)), 6 if i in TIPS else 4, PANEL, 1, cv.LINE_AA)


def hand_label(frame, box, text: str, confidence: float, steady: bool):
    x0, y0, x1, _ = box
    colour = ACCENT if steady else MUTED
    cv.rectangle(frame, (x0, y0), (x1, box[3]), colour, 2)
    label = f"{text}  {confidence:.0%}"
    (w, h), _ = cv.getTextSize(label, FONT, 0.6, 1)
    cv.rectangle(frame, (x0, y0 - h - 12), (x0 + w + 12, y0), colour, -1)
    cv.putText(frame, label, (x0 + 6, y0 - 6), FONT, 0.6, PANEL, 1, cv.LINE_AA)


def trail(frame, points):
    for i, (x, y) in enumerate(points):
        if x or y:
            cv.circle(frame, (int(x), int(y)), 1 + i // 2, ACCENT, 2)


def message_bar(frame, message: str, leading: str | None, progress: float, phrase: str | None):
    """The typed message along the bottom, with a fill bar showing how close the held gesture is to typing."""
    h, w = frame.shape[:2]
    top = h - 84
    overlay = frame.copy()
    cv.rectangle(overlay, (0, top), (w, h), PANEL, -1)
    cv.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    shown = message[-60:] if message else "Hold a gesture to type"
    cv.putText(frame, shown, (16, top + 36), FONT, 0.9, INK if message else MUTED, 2, cv.LINE_AA)
    if leading and phrase is not None and progress > 0:
        cv.rectangle(frame, (16, top + 54), (16 + int((w - 32) * progress), top + 62), ACCENT, -1)
        cv.putText(frame, f'{leading} -> "{phrase.strip() or "space"}"', (16, top + 78), FONT, 0.45, MUTED, 1, cv.LINE_AA)


def label(frame, text: str, org, scale: float = 0.45):
    """Text on a dark box, readable over any camera image."""
    (w, h), base = cv.getTextSize(text, FONT, scale, 1)
    x, y = org
    cv.rectangle(frame, (x - 6, y - h - 6), (x + w + 6, y + base + 4), PANEL, -1)
    cv.putText(frame, text, (x, y), FONT, scale, INK, 1, cv.LINE_AA)


def status(frame, fps: float, recording: str | None, class_id: int | None):
    text = f"{fps:.0f} fps"
    if recording:
        text += f"  |  recording {recording}" + (f" as class {class_id}" if class_id is not None else ", press 0-9")
    label(frame, text, (16, 28), 0.55)


HELP = ("Backspace  delete    C  clear    Esc  quit",
        "K / H, then 0-9  record a hand sign / motion    N  stop recording")


def help_line(frame):
    """Key help in two short lines just above the message bar."""
    h, _ = frame.shape[:2]
    for i, text in enumerate(HELP):
        label(frame, text, (16, h - 128 + i * 24))


def blank(width: int, height: int):
    return np.zeros((height, width, 3), np.uint8)
