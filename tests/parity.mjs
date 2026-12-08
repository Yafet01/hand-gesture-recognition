// The browser classifiers must give the same answers as the TensorFlow Lite models.
// node tests/parity.mjs   (after python export_web.py)
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { mlp, Composer, handShape } from "../docs/gesture.js";

const read = (f) => JSON.parse(readFileSync(new URL(`../docs/${f}`, import.meta.url), "utf8"));
const models = read("models.json");
const parity = read("parity.json");

for (const key of ["sign", "motion"]) {
  let worst = 0;
  for (const { x, p } of parity[key]) {
    const q = mlp(models[key].layers, x);
    worst = Math.max(worst, ...q.map((v, i) => Math.abs(v - p[i])));
    assert.equal(q.indexOf(Math.max(...q)), p.indexOf(Math.max(...p)), `${key}: different label`);
  }
  assert.ok(worst < 1e-4, `${key}: probabilities differ by ${worst}`);
  console.log(`${key}: ${parity[key].length} cases match, largest difference ${worst.toExponential(1)}`);
}

// typing: a steady sign types once, and again only after it is released
const c = new Composer({ Open: "Hello" });
for (let i = 0; i < 20; i++) c.update("Open", 0.95);
for (let i = 0; i < 15; i++) c.update(null);
for (let i = 0; i < 12; i++) c.update("Open", 0.95);
assert.equal(c.message, "Hello Hello");
assert.deepEqual(handShape([[10, 10], [12, 6]]), [0, 0, 0.5, -1]);
console.log("composer and features: ok");

// in-browser training: retrained on the shipped samples, it should read held-out signs about as well as train.py
const { train, turn } = await import("../docs/train.js");
assert.deepEqual(turn([0.5, -1], 0, -1), [-0.5, -1]); // the other hand: x flipped
const rows = readFileSync(new URL("../docs/signs.csv", import.meta.url), "utf8").trim().split("\n").map((l) => l.split(",").map(Number));
const t0 = Date.now();
const fit = await train(rows.map((r) => r.slice(1)), rows.map((r) => r[0]), models.sign.labels.length);
assert.ok(fit.accuracy > 0.9, `trained accuracy ${fit.accuracy}`);
// a model trained only on one hand's shapes must read the other hand too
const { classify } = await import("../docs/gesture.js");
const model = { labels: models.sign.labels, layers: fit.layers };
for (const [name, m] of [["trained in page", model], ["shipped", models.sign]]) {
  const hit = rows.filter((r) => { const p = classify(m, turn(r.slice(1), 0, -1)); return p.index === r[0] && p.confidence >= 0.8; }).length / rows.length;
  assert.ok(hit > 0.95, `${name}: other hand types ${hit}`);
  console.log(`${name}: other hand types ${(hit * 100).toFixed(1)}%`);
}
console.log(`training: ${(fit.accuracy * 100).toFixed(1)}% held out, recall ${fit.recall.map((r) => (r * 100).toFixed(0)).join("/")}, ${Date.now() - t0} ms`);
