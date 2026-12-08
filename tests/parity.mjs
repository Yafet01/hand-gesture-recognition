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
// a sign that flickers must not type again and again
const f = new Composer({ Close: "Help" });
for (let i = 0; i < 100; i++) f.update(i % 20 < 13 ? "Close" : "Open", 0.95);
assert.equal(f.message, "Help");
assert.deepEqual(handShape([[10, 10], [12, 6]]), [0, 0, 0.5, -1]);
const { holdFor } = await import("../docs/gesture.js");
assert.deepEqual([holdFor(33), holdFor(80), holdFor(300)], [{ hold: 12, window: 15 }, { hold: 6, window: 8 }, { hold: 6, window: 8 }]);
console.log("composer and features: ok");

// two hands, a resting hand and MediaPipe's gestures
const { pickSign, handSign } = await import("../docs/gesture.js");
const hand = (label, confidence = 0.9) => ({ label, confidence });
const both = pickSign([hand("Open"), hand("OK", 0.85)], { "OK+Open": "Good morning" });
assert.deepEqual([both.label, both.confidence], ["OK+Open", 0.85]); // either hand order
assert.equal(pickSign([hand("Open"), hand("OK")], {}).label, "Open"); // no phrase for the pair: the left hand
assert.equal(pickSign([hand("Rest"), hand("OK")], {}).label, "OK"); // a resting hand never takes over
assert.equal(pickSign([], {}), null);
const original = models.sign.labels, thumb = { categoryName: "Thumb_Up", score: 0.7 };
assert.equal(handSign(hand("Close"), thumb, original).label, "Thumbs up");
assert.equal(handSign(hand("Pinch"), thumb, original).label, "Pinch"); // what you taught wins
assert.equal(handSign(hand("Rest"), thumb, original).label, "Thumbs up"); // a gesture the sign model never learned
assert.equal(handSign(hand("Close"), { categoryName: "Closed_Fist", score: 0.9 }, original).label, "Close");
console.log("two hands, rest and ready-made gestures: ok");
const { rankVoices } = await import("../docs/gesture.js");
const names = ["Microsoft David - English (United States)", "Google Deutsch", "Google US English", "Microsoft Aria Online (Natural) - English (United States)"];
assert.deepEqual(rankVoices(names.map((name) => ({ name, lang: name.includes("Deutsch") ? "de-DE" : "en-US" }))).map((v) => v.name), [names[3], names[2], names[0]]);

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
// people neither model learned from (HaGRID): signs are read, and resting hands type nothing
const strangers = readFileSync(new URL("./new_people.csv", import.meta.url), "utf8").trim().split("\n").map((l) => l.split(",").map(Number));
const rest = models.sign.labels.indexOf("Rest");
for (const [name, m] of [["trained in page", model], ["shipped", models.sign]]) {
  const said = strangers.map((r) => { const p = classify(m, r.slice(1)); return [r[0], p.confidence >= 0.8 ? p.index : -1]; });
  const signs = said.filter(([y]) => y !== rest), resting = said.filter(([y]) => y === rest);
  const right = signs.filter(([y, p]) => y === p).length / signs.length;
  const typing = resting.filter(([, p]) => p !== -1 && p !== rest).length / resting.length;
  assert.ok(right > 0.97, `${name}: new people read right ${right}`);
  assert.ok(typing < 0.05, `${name}: resting hands that type ${typing}`);
  console.log(`${name}: new people ${(right * 100).toFixed(1)}% right, resting hands typing ${(typing * 100).toFixed(1)}%`);
}
console.log(`training: ${(fit.accuracy * 100).toFixed(1)}% held out, recall ${fit.recall.map((r) => (r * 100).toFixed(0)).join("/")}, ${Date.now() - t0} ms`);
