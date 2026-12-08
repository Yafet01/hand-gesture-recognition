// The same logic as gesture_text/ in Python: features, the two classifiers, and typing.
// Plain functions with no browser APIs, so tests/parity.mjs can run them in Node.

/** Run a small dense network: ReLU between layers, softmax at the end. */
export function mlp(layers, x) {
  let a = Float32Array.from(x);
  layers.forEach(({ w, b }, i) => {
    const out = new Float32Array(b.length);
    for (let o = 0; o < b.length; o++) {
      let s = b[o];
      const row = w[o];
      for (let j = 0; j < a.length; j++) s += row[j] * a[j];
      out[o] = i < layers.length - 1 ? Math.max(0, s) : s;
    }
    a = out;
  });
  const m = Math.max(...a);
  const e = Array.from(a, (v) => Math.exp(v - m));
  const sum = e.reduce((p, v) => p + v, 0);
  return e.map((v) => v / sum);
}

export function classify(model, x) {
  const p = mlp(model.layers, x);
  const index = p.indexOf(Math.max(...p));
  return { index, label: model.labels[index], confidence: p[index] };
}

/** 21 normalised landmarks -> integer pixel points, clamped to the frame (Python: to_pixels). */
export function toPixels(landmarks, width, height, mirror = true) {
  return landmarks.map((lm) => [
    Math.min(width - 1, Math.max(0, Math.trunc((mirror ? 1 - lm.x : lm.x) * width))),
    Math.min(height - 1, Math.max(0, Math.trunc(lm.y * height))),
  ]);
}

/** Landmarks relative to the wrist, flattened, scaled to [-1, 1] (Python: hand_shape_features). */
export function handShape(points) {
  const [x0, y0] = points[0];
  const rel = points.flatMap(([x, y]) => [x - x0, y - y0]);
  const scale = Math.max(...rel.map(Math.abs));
  return scale ? rel.map((v) => v / scale) : rel;
}

/** Fingertip trail relative to its first point, scaled by the frame (Python: motion_features). */
export function motionShape(trail, width, height) {
  if (!trail.length) return [];
  const [x0, y0] = trail[0];
  return trail.flatMap(([x, y]) => [(x - x0) / width, (y - y0) / height]);
}

export const REST = "Rest"; // a relaxed hand, recorded by the user: it types nothing

// MediaPipe gestures our own model has no class for, and what they type to begin with
export const EXTRA = { Thumb_Up: "Thumbs up", Thumb_Down: "Thumbs down", Victory: "Victory", ILoveYou: "I love you" };
export const EXTRA_PHRASES = { "Thumbs up": "Yes", "Thumbs down": "No", Victory: "Peace", "I love you": "I love you" };

/** One hand's sign: one you taught first, then MediaPipe's ready-made gesture, then the original four. */
export function handSign(sign, gesture, original) {
  if (!original.includes(sign.label) && sign.confidence >= 0.8) return sign;
  const extra = gesture && EXTRA[gesture.categoryName];
  return extra && gesture.score >= 0.45 ? { label: extra, confidence: Math.max(0.8, gesture.score) } : sign;
}

/** The name of a two-hand sign. Sorted, so it does not matter which hand makes which. */
export const pairKey = (a, b) => [a, b].sort().join("+");

/** What the hands (left to right) say together: a two-hand sign if it has a phrase, else the first hand not at rest. */
export function pickSign(hands, phrases) {
  const active = hands.filter((h) => h.label !== REST);
  if (active.length === 2) {
    const label = pairKey(active[0].label, active[1].label);
    if (label in phrases) return { label, confidence: Math.min(active[0].confidence, active[1].confidence), hand: active[0] };
  }
  const hand = active[0] ?? hands[0];
  return hand ? { label: hand.label, confidence: hand.confidence, hand } : null;
}

/** The device's English voices, most natural sounding first (the browser's default is often the most robotic). */
export function rankVoices(voices) {
  const score = ({ name, lang }) =>
    (/natural|neural/i.test(name) ? 8 : /premium|enhanced|siri/i.test(name) ? 6 : /google/i.test(name) ? 4 : /samantha|daniel|karen/i.test(name) ? 2 : 0)
    + (/^en[-_](US|GB)/i.test(lang) ? 1 : 0);
  return voices.filter((v) => /^en/i.test(v.lang)).sort((a, b) => score(b) - score(a));
}

/** Votes needed to type, given the milliseconds between analysed frames: about half a second on any device. */
export function holdFor(pace) {
  const hold = Math.min(12, Math.max(6, Math.round(500 / pace)));
  return { hold, window: Math.round(hold * 1.25) };
}

/** Steady-gesture voting and the typed message (Python: Composer). */
export class Composer {
  constructor(phrases, { window = 15, hold = 12, minConfidence = 0.8 } = {}) {
    Object.assign(this, { phrases, window, hold, minConfidence });
    this.text = [];
    this.votes = [];
    this.armed = true;
    this.last = null;
  }

  winner() {
    const counts = new Map();
    let best = null, n = 0;
    for (const v of this.votes) {
      const c = (counts.get(v) ?? 0) + 1;
      counts.set(v, c);
      if (c > n) [best, n] = [v, c]; // tie order can differ from Python's Counter, but typing needs 12 of 15, so no tie types
    }
    return [best, n];
  }

  update(label, confidence = 1) {
    this.votes.push(label && confidence >= this.minConfidence ? label : null);
    while (this.votes.length > this.window) this.votes.shift(); // the window can shrink on a slow device
    const [winner, count] = this.winner();
    const stable = count >= this.hold ? winner : null;
    // another steady sign, or the typed one all but gone: a few flickering frames are not a release
    const released = !stable && this.votes.filter((v) => v === this.last).length <= this.window - this.hold;
    if (released || (stable && stable !== this.last)) [this.armed, this.last] = [true, stable];
    if (stable && this.armed && stable in this.phrases) {
      this.armed = false;
      this.text.push(this.phrases[stable]);
      return this.phrases[stable];
    }
    return null;
  }

  progress() {
    if (!this.armed || !this.votes.length) return 0;
    const [winner, count] = this.winner();
    return winner in this.phrases ? Math.min(1, count / this.hold) : 0;
  }

  leading() {
    return this.votes.length ? this.winner()[0] : null;
  }

  backspace() { this.text.pop(); }
  clear() { this.text = []; }
  get message() { return this.text.join(" "); }
}
