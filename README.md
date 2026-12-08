# Gesture to text

Show hand signs to a webcam and they are typed out as a message, live. Built for my BSc Computer Science final project, *Enhancing Communication through Hand Gesture Recognition* (International Business, Science and Technology University, 2024). The goal was to help people who communicate with gestures, for example with staff at a clinic, by turning signs into text.

**Try it in your browser:** [gesture-to-text.onrender.com](https://gesture-to-text.onrender.com). It runs on your device; the video is never uploaded.

### Your own signs, in the browser

The web version can be customised the same way as the Python app, without installing anything:

1. **Change a phrase:** edit the text next to a sign in the *Your signs* table.
2. **Teach a new sign:** type its name and phrase, press **Record**, and move the sign slowly in front of the camera until 150 samples are captured.
3. **Train:** press **Train**. The network is retrained in the browser on the shipped samples plus yours (a few seconds) and shows how often each sign is read right on held-back samples.
4. **Fix a weak sign:** **Record more** on its row, then train again.
5. **Stop a relaxed hand from typing:** press **Record** on the *Rest* row, rest your hand the ways you usually do, then train.
6. **Use both hands:** pick a sign for each hand under the table and give the pair its own phrase.
7. **Keep it:** everything is saved in the browser. **Export** writes a file you can **Import** elsewhere, and **Reset** restores the original signs.

The web version also reads thumbs up, thumbs down, victory and "I love you" with MediaPipe's Gesture Recognizer, and runs hand tracking in a Web Worker. These, the Rest sign and two-hand signs are web only; the Python app reads the four signs it was trained on.

## How it works

1. **Find the hand.** [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds up to two hands in each frame and returns 21 landmarks per hand.
2. **Describe its shape.** The landmarks are made relative to the wrist and scaled to [-1, 1]. The result is the same wherever the hand is on screen and however far it is from the camera.
3. **Classify the sign.** A small neural network (TensorFlow Lite, about 2,600 parameters) labels the shape Open, Close, Point or OK, with a confidence score.
4. **Track motion.** While pointing, the fingertip's last 16 positions go to a second classifier for stop, clockwise, counter-clockwise or move.
5. **Type only on purpose.** Per-frame predictions flicker, so a sign only types its phrase once it has won 12 of the last 15 frames with at least 80% confidence. It then has to be released before it can type again, so holding a sign doesn't repeat it.

Phrases are set in [phrases.json](phrases.json). A pointing motion can have its own phrase too, for example `"Point:Clockwise": "Again"`.

## Accuracy

Measured by `train.py` on a quarter of the hand-sign data the model never trained on (1,203 samples):

| Sign | Precision | Recall | Samples |
|---|---|---|---|
| Open | 99.5% | 99.7% | 381 |
| Close | 99.0% | 99.5% | 399 |
| Point | 100% | 98.8% | 339 |
| OK | 98.8% | 100% | 84 |
| **Overall** | | **99.4%** | 1,203 |

The samples were all recorded with one hand held upright, so training also adds a mirrored copy (the other hand) and tilted copies (up to 25 degrees). The same test samples mirrored score 99.4% too.

Read these as an upper bound: the data is video frames from the original recording, so test frames look much like training frames. Another person's hand, another camera or poor light will score lower.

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
python train.py             # retrains, prints precision and recall per sign, writes report.json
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

This project builds on [hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by Kazuhito Takahashi, under the Apache License 2.0 (see [LICENSE](LICENSE)). From that project come the landmark preprocessing, the model architecture, the finger-motion classifier and its training data, and 4,450 of the 4,810 hand-sign samples. A copy of its training notebook is in `keypoint_classification_EN.ipynb`, translated to English.

What this project adds:
- the "OK" sign, with 337 samples I recorded, plus 23 more "Close" samples, and a retrained hand-sign model;
- gesture-to-text typing, with voting, a confidence threshold, the release rule, configurable phrases, and backspace and clear;
- confidence scores on screen and two-hand tracking;
- `train.py`, a reproducible retraining script with a stratified split, class weights and a per-sign report;
- the code reorganised into a tested package;
- a fix for a bug in my 2024 version that stopped motion tracking from ever running.
