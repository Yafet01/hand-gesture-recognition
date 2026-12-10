# Gesture to text

[![ci](https://github.com/Yafet01/hand-gesture-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Yafet01/hand-gesture-recognition/actions/workflows/ci.yml)

Show hand signs to a webcam and they are typed out as a message, live. Built for my BSc Computer Science final project, *Enhancing Communication through Hand Gesture Recognition* (International Business, Science and Technology University, 2024). The goal was to help people who communicate with gestures, for example with staff at a clinic, by turning signs into text.

**Try it in your browser:** [gesture-to-text.onrender.com](https://gesture-to-text.onrender.com). It runs on your device; the video is never uploaded.

### Your own signs, in the browser

The web version can be customised the same way as the Python app, without installing anything:

1. **Change a phrase:** edit the text next to a sign in the *Your signs* table.
2. **Teach a new sign:** type its name and phrase, press **Record**, and move the sign slowly in front of the camera until 150 samples are captured.
3. **Train:** press **Train**. The network is retrained in the browser on the shipped samples plus yours (a few seconds) and shows how often each sign is read right on held-back samples.
4. **Fix a weak sign:** **Record more** on its row, then train again.
5. **A relaxed hand types nothing.** If yours still does, press **Record** on the *Rest* row, then train.
6. **Use both hands:** pick a sign for each hand under the table and give the pair its own phrase.
7. **Keep it:** everything is saved in the browser. **Export** writes a file you can **Import** elsewhere, and **Reset** restores the original signs.

The web version also uses MediaPipe's Gesture Recognizer (which adds "I love you" and backs up thumbs up, thumbs down and victory), and runs hand tracking in a Web Worker. "I love you" and two-hand signs are web only.

## How it works

1. **Find the hand.** [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds up to two hands in each frame and returns 21 landmarks per hand.
2. **Describe its shape.** The landmarks are made relative to the wrist and scaled to [-1, 1]. The result is the same wherever the hand is on screen and however far it is from the camera.
3. **Classify the sign.** A small neural network (TensorFlow Lite, about 2,700 parameters) labels the shape Open, Close, Point, OK, Thumbs up, Thumbs down, Victory or Rest (a hand not signing), with a confidence score.
4. **Track motion.** While pointing, the fingertip's last 16 positions go to a second classifier for stop, clockwise, counter-clockwise or move.
5. **Type only on purpose.** Per-frame predictions flicker, so a sign only types its phrase once it has won 12 of the last 15 frames with at least 80% confidence. It then has to be released before it can type again, so holding a sign doesn't repeat it.

Phrases are set in [phrases.json](phrases.json). A pointing motion can have its own phrase too, for example `"Point:Clockwise": "Again"`.

## Accuracy

The model learns from this project's own recordings and from 56,000 hands of other people in [HaGRID](https://github.com/hukenovs/hagrid). Scores are per camera frame, counting a sign only at the 80% confidence the app needs to type.

**On people it never saw** (HaGRID hands; the table covers the first four signs and resting hands):

| | Before (own recordings only) | Now |
|---|---|---|
| Signs read right | 93.2% | **99.5%** |
| Open hand read right | 74.6% | **99.7%** |
| Resting hands that would type something | 89.6% | **1.6%** |

Thumbs up is read right 99.6% of the time, thumbs down 98.8% and victory 99.4%.

On held-out frames of the original recordings (1,203 samples) it reads 97.3% right, with either hand. Those frames score a little lower than before, the price of working for more people.

Limits: HaGRID's landmarks were placed automatically by MediaPipe on still photos, and the photo shape had to be estimated. Your camera and light will differ.

The finger-motion classifier is the original project's model and scores 96.2% on its own data. That data was also used to train it, so treat this figure as a sanity check, not a test.

## Run it

Python 3.10 to 3.12 and a webcam.

```bash
pip install -r requirements.txt
python app.py               # --device 1 for another camera, --hold 8 to type faster
                            # the first run downloads MediaPipe's hand model (8 MB) into model/
```

| Key | Does |
|---|---|
| Backspace | Delete the last phrase |
| C | Clear the message |
| K, then 0 to 9 | Record hand-sign samples for that class (for retraining) |
| H, then 0 to 9 | Record finger-motion samples |
| N | Stop recording |
| Esc | Quit |

To add a gesture: add its name to `model/keypoint_classifier/keypoint_classifier_label.csv` and record samples with K and its number. Then run `python train.py` and give it a phrase in `phrases.json`.

```bash
python train.py             # retrains, prints the scores, writes report.json
python export_web.py        # copies the models and phrases to the browser version in docs/
node tests/parity.mjs       # checks the browser classifiers match Python, and that in-browser training reaches 90%+
python -m pytest tests      # preprocessing and typing logic
```

## Project layout

| Path | What's there |
|---|---|
| `app.py` | Camera loop, keys, recording samples |
| `gesture_text/landmarks.py` | Landmarks to features |
| `gesture_text/classifiers.py` | TensorFlow Lite models that return a label and confidence |
| `gesture_text/composer.py` | Steady-gesture voting and the typed message |
| `gesture_text/drawing.py` | Hand overlays and the message bar |
| `train.py` | Retrains the hand-sign model and writes an accuracy report |
| `docs/` | The browser version: MediaPipe for the browser, the same classifiers and typing rules in JavaScript, and an in-browser trainer (`train.js`) |
| `export_web.py` | Writes the models, phrases and hand-sign samples into `docs/` |
| `render.yaml` | Hosts `docs/` as a free static site on Render |
| `model/` | Training data and the TensorFlow Lite models |

## Credits

The sign model also learns from [HaGRID](https://github.com/hukenovs/hagrid) hand landmarks. The data adapted from it and the model weights trained on it are under HaGRID's license, not Apache 2.0: see [model/hagrid/LICENSE.md](model/hagrid/LICENSE.md).

This project builds on [hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by Kazuhito Takahashi, under the Apache License 2.0 (see [LICENSE](LICENSE)). From that project come the landmark preprocessing, the model architecture, the finger-motion classifier and its training data, and 4,450 of the 4,810 hand-sign samples. A copy of its training notebook is in `keypoint_classification_EN.ipynb`, translated to English.

What this project adds:
- the "OK" sign, with 337 samples I recorded, plus 23 more "Close" samples, and a retrained hand-sign model;
- gesture-to-text typing, with voting, a confidence threshold, the release rule, configurable phrases, and backspace and clear;
- confidence scores on screen and two-hand tracking;
- `train.py`, a reproducible retraining script with a stratified split and a score report;
- the code reorganised into a tested package;
- a fix for a bug in my 2024 version that stopped motion tracking from ever running.
