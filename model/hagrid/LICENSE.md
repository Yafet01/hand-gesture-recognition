# Data adapted from HaGRID

`train.csv.gz` and `test.csv.gz` here, `tests/new_people.csv`, the HaGRID rows of `docs/signs.csv`, and the
hand-sign model weights trained on them (`keypoint_classifier.tflite`, the `sign` model in `docs/models.json`)
are adapted from [HaGRID](https://github.com/hukenovs/hagrid), HAnd Gesture Recognition Image Dataset, by
Alexander Kapitanov, Karina Kvanchiani, Alexander Nagaev and others
([paper](https://arxiv.org/abs/2412.01508)).

They are shared under HaGRID's license, a "public license with attribution and conditions reserved"
based on CC BY-SA 4.0: <https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf>.
The Apache License 2.0 in this repository does not apply to them. HaGRID is provided without warranties.

**Changes made:** only the hand landmarks were used; they were sampled, made relative to the wrist and scaled,
rounded, and the gestures renamed (palm and stop to Open, fist to Close, one to Point, ok to OK,
like to Thumbs up, dislike to Thumbs down, peace to Victory, no_gesture to Rest). See `hagrid_sample.py`.
