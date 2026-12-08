// Trains the hand-sign network in the browser: the same shape as train.py (42 -> 40 -> 20 -> signs),
// ReLU, softmax, class weights, Adam. No browser APIs, so tests/parity.mjs runs it in Node.
import { mlp } from "./gesture.js";

/** Seeded random numbers, so the same samples train the same model. */
export function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Hold out a share of each sign's samples for testing. Returns [trainIndices, testIndices]. */
export function split(y, testShare, rand) {
  const train = [], test = [];
  const byClass = new Map();
  y.forEach((c, i) => byClass.set(c, [...(byClass.get(c) ?? []), i]));
  for (const idx of byClass.values()) {
    shuffle(idx, rand);
    const n = Math.round(idx.length * testShare);
    test.push(...idx.slice(0, n));
    train.push(...idx.slice(n));
  }
  return [train, test];
}

function shuffle(a, rand) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** The same shape tilted by `angle` radians, rescaled to [-1, 1] (train.py: augment). `flip` makes it the other hand. */
export function turn(x, angle, flip = 1) {
  const cos = Math.cos(angle), sin = Math.sin(angle), out = new Array(x.length);
  let max = 1e-9;
  for (let i = 0; i < x.length; i += 2) {
    const px = x[i] * flip, py = x[i + 1];
    out[i] = px * cos - py * sin;
    out[i + 1] = px * sin + py * cos;
    max = Math.max(max, Math.abs(out[i]), Math.abs(out[i + 1]));
  }
  return out.map((v) => v / max);
}

/**
 * Train on samples X (arrays of 42 numbers) with class indices y.
 * Returns { layers, recall, accuracy }: layers in the models.json format, recall per class on the held-out quarter.
 */
export async function train(X, y, nClasses, { hidden = [40, 20], epochs = 15, batch = 64, lr = 0.003, seed = 42, onEpoch } = {}) {
  const rand = random(seed);
  const sizes = [X[0].length, ...hidden, nClasses];
  const L = sizes.length - 1;
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const W = [], B = [], gW = [], gB = [], mW = [], vW = [], mB = [], vB = [];
  for (let l = 0; l < L; l++) {
    const [n, m] = [sizes[l + 1], sizes[l]];
    W[l] = Float32Array.from({ length: n * m }, () => gauss() * Math.sqrt(2 / m));
    B[l] = new Float32Array(n);
    for (const arr of [gW, mW, vW]) arr[l] = new Float32Array(n * m);
    for (const arr of [gB, mB, vB]) arr[l] = new Float32Array(n);
  }

  const [kept, testIdx] = split(y, 0.25, rand);
  // learn from both hands and a few tilts, so a sign recorded with one hand works with either
  const tilt = () => (rand() - 0.5) * (Math.PI / 3.6); // up to 25 degrees
  const Xa = [], ya = [];
  for (const i of kept) {
    Xa.push(X[i], turn(X[i], 0, -1), turn(X[i], tilt()), turn(X[i], tilt(), -1));
    ya.push(y[i], y[i], y[i], y[i]);
  }
  const trainIdx = ya.map((_, i) => i);
  // class weights, so a sign with few samples is not drowned out by the four built-in ones
  const counts = new Array(nClasses).fill(0);
  trainIdx.forEach((i) => counts[ya[i]]++);
  const weight = counts.map((c) => (c ? trainIdx.length / (nClasses * c) : 0));

  const acts = sizes.map((n) => new Float32Array(n));
  const deltas = sizes.map((n) => new Float32Array(n));
  let step = 0;
  const [b1, b2, eps] = [0.9, 0.999, 1e-7];

  for (let epoch = 0; epoch < epochs; epoch++) {
    shuffle(trainIdx, rand);
    for (let start = 0; start < trainIdx.length; start += batch) {
      const chunk = trainIdx.slice(start, start + batch);
      for (let l = 0; l < L; l++) { gW[l].fill(0); gB[l].fill(0); }
      for (const i of chunk) {
        acts[0].set(Xa[i]);
        for (let l = 0; l < L; l++) {
          const [n, m, a, out] = [sizes[l + 1], sizes[l], acts[l], acts[l + 1]];
          for (let o = 0; o < n; o++) {
            let s = B[l][o];
            for (let j = 0; j < m; j++) s += W[l][o * m + j] * a[j];
            out[o] = l < L - 1 ? Math.max(0, s) : s;
          }
        }
        const z = acts[L], top = Math.max(...z);
        let sum = 0;
        for (let o = 0; o < nClasses; o++) sum += (z[o] = Math.exp(z[o] - top));
        for (let o = 0; o < nClasses; o++) deltas[L][o] = (z[o] / sum - (o === ya[i] ? 1 : 0)) * weight[ya[i]];
        for (let l = L - 1; l >= 0; l--) {
          const [n, m, a, d] = [sizes[l + 1], sizes[l], acts[l], deltas[l + 1]];
          for (let o = 0; o < n; o++) {
            gB[l][o] += d[o];
            for (let j = 0; j < m; j++) gW[l][o * m + j] += d[o] * a[j];
          }
          if (l > 0) {
            for (let j = 0; j < m; j++) {
              let s = 0;
              for (let o = 0; o < n; o++) s += W[l][o * m + j] * d[o];
              deltas[l][j] = a[j] > 0 ? s : 0;
            }
          }
        }
      }
      step++;
      const c1 = 1 - b1 ** step, c2 = 1 - b2 ** step;
      for (let l = 0; l < L; l++) {
        for (const [p, g, m, v] of [[W[l], gW[l], mW[l], vW[l]], [B[l], gB[l], mB[l], vB[l]]]) {
          for (let k = 0; k < p.length; k++) {
            const gk = g[k] / chunk.length;
            m[k] = b1 * m[k] + (1 - b1) * gk;
            v[k] = b2 * v[k] + (1 - b2) * gk * gk;
            p[k] -= (lr * (m[k] / c1)) / (Math.sqrt(v[k] / c2) + eps);
          }
        }
      }
    }
    await onEpoch?.(epoch + 1, epochs);
  }

  const layers = W.map((w, l) => ({
    w: Array.from({ length: sizes[l + 1] }, (_, o) => Array.from(w.subarray(o * sizes[l], (o + 1) * sizes[l]), round)),
    b: Array.from(B[l], round),
  }));
  const hits = new Array(nClasses).fill(0), seen = new Array(nClasses).fill(0);
  for (const i of testIdx) {
    const p = mlp(layers, X[i]);
    seen[y[i]]++;
    if (p.indexOf(Math.max(...p)) === y[i]) hits[y[i]]++;
  }
  return {
    layers,
    recall: seen.map((n, c) => (n ? hits[c] / n : null)),
    accuracy: hits.reduce((a, b) => a + b, 0) / Math.max(1, testIdx.length),
  };
}

const round = (v) => Math.round(v * 1e6) / 1e6;
