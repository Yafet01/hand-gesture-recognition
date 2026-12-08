import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import { classify, Composer, handShape, motionShape, toPixels } from "./gesture.js";
import { train } from "./train.js";
import { handIcon } from "./hands.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const TRAIL = 16;          // fingertip positions the motion classifier reads
const POINT = "Point";     // the sign whose fingertip is tracked for motion
const INDEX_TIP = 8;
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const TIPS = new Set([4, 8, 12, 16, 20]);
const GREEN = "#5ac85a", INK = "#f5f5f5", PANEL = "#1d1c1a", MUTED = "#969696";
const STORE = "gesture-to-text:custom";  // this browser's phrases, recorded samples and trained model
const TARGET = 150;                      // samples to record for a new sign
const MIN_SAMPLES = 30;                  // fewer than this and a sign is left out of training

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");

const [models, basePhrases] = await Promise.all(["models.json", "phrases.json"].map((f) => fetch(f).then((r) => r.json())));
let saved = load();
const phrases = { ...(saved.phrases ?? basePhrases) }; // the composer keeps this object, so edits change it in place
const outdated = dropOutdated(saved);
let signModel = saved.model ?? models.sign;
const composer = new Composer(phrases);
const trail = [], motionVotes = [];
let landmarker, running = false, recording = null, seen = null, frameNo = 0, videoTime = -1, loop = 0;

renderSigns();
renderTable();

$("startBtn").addEventListener("click", start);
$("backBtn").addEventListener("click", () => { composer.backspace(); render(); });
$("clearBtn").addEventListener("click", () => { composer.clear(); render(); });
$("copyBtn").addEventListener("click", async () => {
  if (!composer.message) return;
  try {
    await navigator.clipboard.writeText(composer.message);
    $("copyBtn").textContent = "Copied";
  } catch {
    $("copyBtn").textContent = "Copy blocked: select the message and copy it";
  }
  setTimeout(() => ($("copyBtn").textContent = "Copy"), 1500);
});
if ("speechSynthesis" in window) {
  $("speakBtn").addEventListener("click", () => {
    speechSynthesis.cancel();
    if (composer.message) speechSynthesis.speak(new SpeechSynthesisUtterance(composer.message));
  });
} else $("speakBtn").hidden = true;
$("stopCameraBtn").addEventListener("click", stopCamera);
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, textarea")) return; // Ctrl+C must copy, not clear
  if (e.key === "Backspace") { composer.backspace(); render(); e.preventDefault(); }
  if (e.key === "c" || e.key === "C") { composer.clear(); render(); }
});

// start loading the hand tracker straight away, so pressing the button only waits for the camera
const trackerReady = loadTracker();

async function loadTracker() {
  const vision = await FilesetResolver.forVisionTasks(WASM);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: HAND_MODEL, delegate },
    runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: 0.7, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(vision, options("GPU"));
  } catch {
    return HandLandmarker.createFromOptions(vision, options("CPU")); // no usable GPU in this browser
  }
}

async function start() {
  if (running) return;
  const btn = $("startBtn"), note = $("startNote");
  btn.disabled = true;
  $("error").hidden = true;
  btn.textContent = "Waiting for permission…";
  note.textContent = "Your browser is asking to use the camera. Look for the prompt next to the address bar and choose Allow.";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540, facingMode: "user" }, audio: false });
    btn.textContent = "Loading hand tracking…";
    note.textContent = "Downloading the hand model, about 8 MB. This takes a few seconds the first time.";
    landmarker = await trackerReady;
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    $("start").hidden = true;
    $("live").hidden = $("stopCameraBtn").hidden = false;
    running = true;
    videoTime = -1;
    loop = requestAnimationFrame(frame);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "Try again";
    note.textContent = "The video stays on this device. Hand tracking and the sign model run in your browser, and nothing is uploaded.";
    $("error").hidden = false;
    $("error").textContent =
      err.name === "NotAllowedError" ? "Camera access was blocked. Click the camera icon in the address bar, allow it, then try again."
      : err.name === "NotFoundError" ? "No camera was found on this device."
      : err.name === "NotReadableError" ? "The camera is busy. Close other apps or tabs using it, then try again."
      : `Could not start: ${err.message}`;
  }
}

function stopCamera() {
  stopRecording();
  running = false;
  cancelAnimationFrame(loop);
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  trail.length = motionVotes.length = composer.votes.length = 0;
  seen = null;
  $("start").hidden = false;
  $("startBtn").disabled = false;
  $("startBtn").textContent = "Turn on camera";
  $("startNote").textContent = "The camera is off. Your message is kept.";
  $("live").hidden = $("stopCameraBtn").hidden = $("status").hidden = true;
  render();
}

function frame(now) {
  loop = requestAnimationFrame(frame);
  if (video.currentTime === videoTime) return; // the screen refreshes faster than the camera: skip repeats
  videoTime = video.currentTime;
  const w = canvas.width, h = canvas.height;
  const result = landmarker.detectForVideo(video, now);

  ctx.save();
  ctx.scale(-1, 1); // mirror, so moving right moves right on screen
  ctx.drawImage(video, -w, 0, w, h);
  ctx.restore();

  let typed = null, conf = 0, pointing = false;
  seen = null;
  frameNo++;
  result.landmarks.forEach((lm, i) => {
    const pts = toPixels(lm, w, h);
    const shape = handShape(pts);
    const sign = classify(signModel, shape);
    if (i === 0 && recording && now > recording.from && frameNo % 2 === 0) recordSample(shape); // every other frame, for variety
    if (i === 0) { // the first hand drives typing and motion
      [typed, conf] = [sign.label, sign.confidence];
      seen = sign;
      pointing = sign.label === POINT;
      trail.push(pointing ? pts[INDEX_TIP] : [0, 0]);
    }
    skeleton(pts);
    handLabel(pts, sign, i === 0 && composer.leading() === sign.label);
  });
  if (!result.landmarks.length) trail.push([0, 0]);
  if (trail.length > TRAIL) trail.shift();

  if (trail.length === TRAIL) {
    const m = classify(models.motion, motionShape(trail, w, h));
    motionVotes.push(m.confidence >= 0.5 ? m.label : models.motion.labels[0]);
    if (motionVotes.length > TRAIL) motionVotes.shift();
  }
  if (pointing && motionVotes.length) {
    const label = `${POINT}:${mostCommon(motionVotes)}`;
    typed = label in phrases ? label : POINT;
  }
  if (!recording) composer.update(typed, conf); // no typing while recording samples
  drawTrail();

  $("status").hidden = !recording;
  if (recording) $("status").textContent = now < recording.from ? `Get ready: ${recording.label}` : `Recording ${recording.label}: ${recording.count} of ${TARGET}`;
  render();
}

let shown = null;
function render() {
  const msg = composer.message, leading = composer.leading();
  if (msg !== shown) {
    shown = msg;
    $("message").innerHTML = msg ? escape(msg) : '<span class="placeholder">Hold a sign to type</span>';
  }
  $("holdBar").style.width = `${composer.progress() * 100}%`;
  if (running) coach(leading);
  for (const li of $("signs").children) li.classList.toggle("active", li.dataset.sign === (leading ?? seen?.label));
}

/** The line under the video: what the camera sees and why it is or is not typing. */
let iconFor = null;
function coach(leading) {
  const label = leading ?? seen?.label ?? null;
  if (label !== iconFor) { // redraw only on change, so the animation is not restarted every frame
    iconFor = label;
    $("liveIcon").innerHTML = label ? handIcon(label) : "";
  }
  const phrase = leading && phrases[leading];
  const text = recording ? `Recording ${recording.label}. Typing is paused.`
    : !seen ? "Show your hand to the camera"
    : !leading ? `Not sure yet: ${seen.label} ${Math.round(seen.confidence * 100)}%. Face your palm to the camera and hold still.`
    : !phrase ? `${leading} types nothing`
    : !composer.armed && composer.last === leading ? `Typed "${phrase.trim() || "space"}". Drop your hand to type it again.`
    : `Hold it: ${leading} types "${phrase.trim() || "space"}"`;
  if ($("next").textContent !== text) $("next").textContent = text;
}

function skeleton(pts) {
  ctx.lineCap = "round";
  for (const [lineWidth, colour] of [[5, PANEL], [2, INK]]) {
    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = colour;
    ctx.beginPath();
    for (const [a, b] of BONES) { ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); }
    ctx.stroke();
  }
  pts.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x, y, TIPS.has(i) ? 6 : 4, 0, 2 * Math.PI);
    ctx.fillStyle = TIPS.has(i) ? GREEN : INK;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = PANEL;
    ctx.stroke();
  });
}

function handLabel(pts, sign, steady) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs) - 8, y0 = Math.min(...ys) - 8, x1 = Math.max(...xs) + 8, y1 = Math.max(...ys) + 8;
  const colour = steady ? GREEN : MUTED;
  ctx.lineWidth = 2;
  ctx.strokeStyle = colour;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  const text = `${sign.label}  ${Math.round(sign.confidence * 100)}%`;
  ctx.font = "500 15px system-ui, sans-serif";
  const tw = ctx.measureText(text).width;
  ctx.fillStyle = colour;
  ctx.fillRect(x0 - 1, y0 - 26, tw + 16, 26);
  ctx.fillStyle = PANEL;
  ctx.fillText(text, x0 + 7, y0 - 8);
}

function drawTrail() {
  ctx.strokeStyle = GREEN;
  ctx.lineWidth = 2;
  trail.forEach(([x, y], i) => {
    if (!x && !y) return;
    ctx.beginPath();
    ctx.arc(x, y, 1 + i / 2, 0, 2 * Math.PI);
    ctx.stroke();
  });
}

function mostCommon(items) {
  const counts = new Map();
  items.forEach((v) => counts.set(v, (counts.get(v) ?? 0) + 1));
  return [...counts].sort((a, b) => b[1] - a[1])[0][0];
}

function escape(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// ---- your own signs: phrases, recording, training, saving --------------------------------

function load() {
  try { return JSON.parse(localStorage.getItem(STORE)) ?? {}; } catch { return {}; }
}

function save() {
  try {
    localStorage.setItem(STORE, JSON.stringify(saved));
  } catch {
    $("trainText").textContent = "This browser has no room left to save. Export your signs, then delete some samples.";
  }
}

// a model trained before the network changed knows one hand only, so use the new one (samples are kept)
function dropOutdated(data) {
  if (!data.model || data.model.layers[0].w.length === models.sign.layers[0].w.length) return false;
  delete data.model;
  delete data.recall;
  return true;
}

function builtIn(label) { return models.sign.labels.includes(label); }
function allLabels() { return [...new Set([...models.sign.labels, ...signModel.labels, ...Object.keys(saved.samples ?? {})])]; }

function renderSigns() {
  $("signs").innerHTML = Object.entries(phrases)
    .filter(([sign]) => signModel.labels.includes(sign.split(":")[0]))
    .map(([sign, text]) => `<li data-sign="${escape(sign)}">${handIcon(sign)}<span class="phrase">${escape(text.trim() || "space")}</span><span class="name">${escape(sign.replace(":", ", moving "))}</span></li>`)
    .join("");
}

function renderTable() {
  $("signRows").innerHTML = allLabels().map((label) => {
    const n = saved.samples?.[label]?.length ?? 0;
    const r = saved.recall?.[label];
    const read = signModel.labels.includes(label) ? (r == null ? '<span class="muted" title="Shown after you train in this browser">–</span>' : `${Math.round(r * 100)}%`) : '<span class="muted">Train to use</span>';
    return `<tr data-label="${escape(label)}">
      <td><span class="sign-name">${handIcon(label)}${escape(label)}${builtIn(label) ? "" : ' <span class="muted">yours</span>'}</span></td>
      <td><input aria-label="What ${escape(label)} types" value="${escape(phrases[label] ?? "")}" placeholder="Types nothing" maxlength="60"></td>
      <td class="num">${n || '<span class="muted">0</span>'}</td>
      <td class="num">${read}</td>
      <td><button class="btn small" data-act="more" type="button">Record more</button>${builtIn(label) ? "" : ' <button class="btn small" data-act="delete" type="button">Delete</button>'}</td>
    </tr>`;
  }).join("");
}

$("signRows").addEventListener("input", (e) => {
  const label = e.target.closest("tr").dataset.label;
  if (e.target.value.trim()) phrases[label] = e.target.value;
  else delete phrases[label]; // an empty phrase means the sign types nothing
  saved.phrases = { ...phrases };
  save();
  renderSigns();
});

$("signRows").addEventListener("click", (e) => {
  const act = e.target.dataset.act;
  if (!act) return;
  const label = e.target.closest("tr").dataset.label;
  if (act === "more") return record(label);
  if (!confirm(`Delete ${label} and its recorded samples? This cannot be undone.`)) return;
  if (saved.samples) delete saved.samples[label];
  delete phrases[label];
  saved.phrases = { ...phrases };
  save();
  renderSigns();
  renderTable();
  if (signModel.labels.includes(label)) $("trainText").textContent = `Train again to take ${label} out of the model.`;
});

$("newSign").addEventListener("submit", (e) => {
  e.preventDefault();
  const label = $("newName").value.trim(), phrase = $("newPhrase").value;
  if (label.includes(":")) return ($("trainText").textContent = "A sign name cannot contain a colon.");
  if (allLabels().includes(label)) return ($("trainText").textContent = `${label} already exists. Use Record more on its row.`);
  phrases[label] = phrase;
  saved.phrases = { ...phrases };
  save();
  $("newName").value = $("newPhrase").value = "";
  record(label);
});

async function record(label) {
  if (!running) {
    $("stage").scrollIntoView({ behavior: "smooth", block: "start" });
    await start();
    if (!running) return;
  }
  recording = { label, count: 0, from: performance.now() + 2000 }; // two seconds to get the hand in place
  $("recorder").hidden = false;
  $("recordText").textContent = `Get ready to show ${label}…`;
  $("recordBar").style.width = "0";
  $("stage").scrollIntoView({ behavior: "smooth", block: "start" });
}

function recordSample(shape) {
  const samples = (saved.samples ??= {});
  (samples[recording.label] ??= []).push(shape.map((v) => Math.round(v * 1000) / 1000));
  recording.count++;
  $("recordText").textContent = `Recording ${recording.label}: ${recording.count} of ${TARGET}. Move your hand slowly: nearer, further, tilted.`;
  $("recordBar").style.width = `${(recording.count / TARGET) * 100}%`;
  if (recording.count >= TARGET) stopRecording();
}

function stopRecording() {
  if (!recording) return;
  const { label, count } = recording;
  recording = null;
  $("recorder").hidden = true;
  save();
  renderTable();
  $("trainText").textContent = count ? `Recorded ${count} samples of ${label}. Press Train to use them.` : "Nothing recorded: no hand was seen.";
  $("trainBtn").scrollIntoView({ behavior: "smooth", block: "center" });
}
$("stopBtn").addEventListener("click", stopRecording);

let baseSamples;
$("trainBtn").addEventListener("click", async () => {
  const btn = $("trainBtn"), text = $("trainText");
  btn.disabled = true;
  try {
    baseSamples ??= (await (await fetch("signs.csv")).text()).trim().split("\n").map((l) => l.split(",").map(Number));
    const mine = Object.entries(saved.samples ?? {});
    const skipped = mine.filter(([l, s]) => !builtIn(l) && s.length < MIN_SAMPLES).map(([l]) => l);
    const labels = [...models.sign.labels, ...mine.map(([l]) => l).filter((l) => !builtIn(l) && !skipped.includes(l))];
    const X = baseSamples.map((r) => r.slice(1)), y = baseSamples.map((r) => r[0]);
    for (const [l, s] of mine) {
      const c = labels.indexOf(l);
      if (c >= 0) for (const x of s) { X.push(x); y.push(c); }
    }
    const fit = await train(X, y, labels.length, {
      onEpoch: (e, n) => { text.textContent = `Training on ${X.length.toLocaleString()} samples… ${Math.round((e / n) * 100)}%`; return new Promise((r) => setTimeout(r)); },
    });
    signModel = { labels, layers: fit.layers };
    saved.model = signModel;
    saved.recall = Object.fromEntries(labels.map((l, i) => [l, fit.recall[i]]));
    save();
    renderSigns();
    renderTable();
    const weak = labels.filter((l) => saved.recall[l] < 0.9);
    text.textContent = `Done. It read ${Math.round(fit.accuracy * 100)}% of held-back samples right.`
      + (weak.length ? ` Record more of ${weak.join(", ")} to improve ${weak.length > 1 ? "them" : "it"}.` : "")
      + (skipped.length ? ` Left out ${skipped.join(", ")}: record at least ${MIN_SAMPLES} samples first.` : "");
  } catch (err) {
    text.textContent = `Training failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

$("exportBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify({ ...saved, phrases }, null, 1)], { type: "application/json" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "gesture-signs.json" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000); // revoking at once can cancel the download in some browsers
});

$("importFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (!valid(data)) throw new Error("not a signs file exported from this page");
    saved = data;
    Object.keys(phrases).forEach((k) => delete phrases[k]);
    Object.assign(phrases, data.phrases ?? basePhrases);
    dropOutdated(data);
    signModel = data.model ?? models.sign;
    save();
    renderSigns();
    renderTable();
    $("trainText").textContent = `Imported ${file.name}.`;
  } catch (err) {
    $("trainText").textContent = `Could not import: ${err.message}`;
  }
});

/** Check an imported file has the shapes this page writes, so a bad file cannot break the classifier. */
function valid(d) {
  const isObj = (o) => o && typeof o === "object" && !Array.isArray(o);
  if (!isObj(d)) return false;
  if (d.phrases != null && !(isObj(d.phrases) && Object.values(d.phrases).every((v) => typeof v === "string"))) return false;
  if (d.samples != null && !(isObj(d.samples) && Object.values(d.samples).every((s) => Array.isArray(s)
    && s.every((x) => Array.isArray(x) && x.length === 42 && x.every(Number.isFinite))))) return false;
  if (d.model != null) {
    const { labels, layers } = d.model;
    if (!Array.isArray(labels) || !Array.isArray(layers) || !layers.length) return false;
    let width = 42;
    for (const { w, b } of layers) {
      if (!Array.isArray(w) || !Array.isArray(b) || w.length !== b.length) return false;
      if (!w.every((row) => Array.isArray(row) && row.length === width && row.every(Number.isFinite))) return false;
      width = b.length;
    }
    if (width !== labels.length) return false;
  }
  return true;
}

$("resetBtn").addEventListener("click", () => {
  if (!confirm("Remove your signs, samples and phrases, and go back to the original four signs?")) return;
  localStorage.removeItem(STORE);
  saved = {};
  Object.keys(phrases).forEach((k) => delete phrases[k]);
  Object.assign(phrases, basePhrases);
  signModel = models.sign;
  renderSigns();
  renderTable();
  $("trainText").textContent = "Back to the original signs.";
});
if (outdated) $("trainText").textContent = "The sign model was updated. If you added your own signs, press Train to bring them back.";
