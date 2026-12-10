import { classify, Composer, EXTRA, EXTRA_PHRASES, handShape, handSign, holdFor, motionShape, pairKey, pickSign, rankVoices, REST, toPixels } from "./gesture.js";
import { loadTracker } from "./tracker.js";
import { train } from "./train.js";
import { handIcon } from "./hands.js";

const TRAIL = 16;          // fingertip positions the motion classifier reads
const POINT = "Point";     // the sign whose fingertip is tracked for motion
const INDEX_TIP = 8;
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const TIPS = new Set([4, 8, 12, 16, 20]);
const GREEN = "#5ac85a", INK = "#f5f5f5", PANEL = "#1d1c1a", MUTED = "#969696";
const STORE = "gesture-to-text:custom";  // this browser's phrases, recorded samples and trained model
const VOICE = "gesture-to-text:voice";   // the voice chosen for Speak
const TARGET = 150;                      // samples to record for a new sign
const MIN_SAMPLES = 30;                  // fewer than this and a sign is left out of training

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");

const [models, basePhrases] = await Promise.all(["models.json", "phrases.json"].map((f) => fetch(f).then((r) => r.json())));
let saved = load();
const defaults = { ...basePhrases, ...EXTRA_PHRASES };
const READY = Object.values(EXTRA);            // signs MediaPipe knows without training
const phrases = withDefaults(saved);           // the composer keeps this object, so edits change it in place
const outdated = dropOutdated(saved);
let signModel = saved.model ?? models.sign;
const composer = new Composer(phrases);
const trail = [], motionVotes = [];
let tracker, running = false, recording = null, seen = null, frameNo = 0, videoTime = -1, loop = 0;
let hands = [], busy = false, camera = 0;     // camera counts restarts, so a late result is thrown away
let pace = 33, lastResult = 0;                 // typical milliseconds between analysed frames

renderSigns();
renderTable();

$("startBtn").addEventListener("click", start);
$("sampleBtn").addEventListener("click", playSample);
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
// ---- Speak: the device's own voices, or the natural voice in voice-worker.js ------------

let voices = [], voiceWorker, spoken, player; // spoken: the last natural audio, so replaying is instant

function listVoices() { // the device's list arrives late in some browsers
  voices = rankVoices(window.speechSynthesis?.getVoices() ?? []);
  const chosen = localStorage.getItem(VOICE);
  $("voice").innerHTML = voices.map((v) => `<option value="${escape(v.name)}">${escape(v.name.replace(/^Microsoft | - English.*$/g, ""))}${v.localService ? "" : " · online"}</option>`).join("")
    + '<option value="natural">Natural (92 MB download, once)</option>';
  if (chosen === "natural" || voices.some((v) => v.name === chosen)) $("voice").value = chosen;
}

function speak(text) {
  window.speechSynthesis?.cancel();
  player?.pause();
  if (!text) return;
  if ($("voice").value === "natural") return speakNatural(text);
  const say = new SpeechSynthesisUtterance(text);
  say.voice = voices.find((v) => v.name === $("voice").value) ?? null;
  window.speechSynthesis?.speak(say);
}

function speakNatural(text) {
  if (spoken?.text === text) return play(spoken.url);
  if (!voiceWorker) {
    voiceWorker = new Worker(new URL("./voice-worker.js", import.meta.url), { type: "module" });
    voiceWorker.onmessage = ({ data }) => {
      if (data.progress != null) return ($("speakBtn").textContent = `Getting voice ${Math.round(data.progress)}%`);
      if (data.error) return voiceFailed(data.error);
      if (spoken) URL.revokeObjectURL(spoken.url);
      spoken = { text: data.text, url: URL.createObjectURL(data.audio) };
      play(spoken.url);
    };
    voiceWorker.onerror = (e) => { voiceWorker = undefined; voiceFailed(e.message); };
  }
  $("speakBtn").textContent = "Preparing…";
  voiceWorker.postMessage(text);
}

function play(url) {
  $("speakBtn").textContent = "Speak";
  player = new Audio(url);
  player.play().catch(() => ($("speakBtn").textContent = "Press to play")); // some browsers want a fresh click
}

function voiceFailed(reason) {
  console.warn("Natural voice failed:", reason);
  $("speakBtn").textContent = "Voice failed, try again";
  setTimeout(() => ($("speakBtn").textContent = "Speak"), 3000);
}

listVoices();
window.speechSynthesis?.addEventListener("voiceschanged", listVoices);
$("voice").addEventListener("change", () => {
  localStorage.setItem(VOICE, $("voice").value);
  speak(composer.message || "This is how I sound."); // let them hear the choice
});
$("speakBtn").addEventListener("click", () => speak(composer.message));
$("stopCameraBtn").addEventListener("click", stopCamera);
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, textarea")) return; // Ctrl+C must copy, not clear
  if (e.key === "Backspace") { composer.backspace(); render(); e.preventDefault(); }
  if (e.key === "c" || e.key === "C") { composer.clear(); render(); }
});

// start loading the hand tracker straight away, so pressing the button only waits for the camera
const trackerReady = loadTracker();
trackerReady.catch(() => {}); // reported when the camera is turned on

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
    tracker = await trackerReady;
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
    note.textContent = "The video stays on this device. Hand tracking and the sign model run in your browser, and no video is uploaded.";
    $("error").hidden = false;
    $("error").textContent =
      err.name === "NotAllowedError" ? "Camera access was blocked. Click the camera icon in the address bar, allow it, then try again."
      : err.name === "NotFoundError" ? "No camera was found on this device."
      : err.name === "NotReadableError" ? "The camera is busy. Close other apps or tabs using it, then try again."
      : `Could not start: ${err.message}`;
  }
}

/** No camera: replay recorded hand shapes through the same sign model and typing rules, drawn as a moving skeleton. */
let sampleTimer = 0;
async function playSample() {
  if (running) return;
  const shapes = await fetch("sample.json").then((r) => r.json());
  // each sign held about 1.6 s, then a short gap with no hand, as a person would drop their hand between signs
  const script = ["Open", "Thumbs up", "OK", "Victory"].flatMap((s) => [...Array(48).fill(s), ...Array(18).fill(null)]);
  canvas.width = 960;
  canvas.height = 540;
  $("start").hidden = $("error").hidden = true;
  $("live").hidden = $("stopCameraBtn").hidden = false;
  $("stopCameraBtn").textContent = "Stop sample";
  running = true;
  const session = ++camera;
  const paint = (now) => { if (session !== camera) return; loop = requestAnimationFrame(paint); draw(now); };
  loop = requestAnimationFrame(paint);
  let i = 0;
  sampleTimer = setInterval(() => {
    if (i >= script.length) {
      stopCamera();
      $("startNote").textContent = "That was a recorded sample. Turn on your camera to try it with your own hand.";
      return;
    }
    const s = shapes[script[i]];
    const landmarks = s ? [fit(s, 480 + 30 * Math.sin(i / 20), 210 + 10 * Math.sin(i / 13))] : [];
    update({ landmarks, gestures: [] }, performance.now());
    i++;
  }, 33);
}

/** A hand shape scaled to fit a 420 x 300 box centred on (cx, cy), above the caption, as tracker landmarks (mirrored x). */
function fit(s, cx, cy) {
  const xs = s.filter((_, k) => k % 2 === 0), ys = s.filter((_, k) => k % 2 === 1);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const r = Math.min(420 / (x1 - x0), 300 / (y1 - y0));
  return xs.map((x, k) => ({ x: 1 - (cx + (x - (x0 + x1) / 2) * r) / 960, y: (cy + (ys[k] - (y0 + y1) / 2) * r) / 540 }));
}

function stopCamera() {
  stopRecording();
  clearInterval(sampleTimer);
  $("stopCameraBtn").textContent = "Turn camera off";
  running = false;
  camera++;
  cancelAnimationFrame(loop);
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  trail.length = motionVotes.length = composer.votes.length = hands.length = 0;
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
  draw(now);
  if (busy || video.currentTime === videoTime) return; // one frame at a time, and never the same one twice
  videoTime = video.currentTime;
  busy = true;
  const session = camera;
  tracker.detect(video, now)
    .then((result) => { if (running && session === camera) update(result, performance.now()); })
    .catch((err) => {
      if (session !== camera) return;
      stopCamera();
      $("error").hidden = false;
      $("error").textContent = `Hand tracking stopped: ${err.message}. Reload the page to try again.`;
    })
    .finally(() => (busy = false));
}

/** Runs on every screen refresh: the live picture with the latest hands on top. */
function draw(now) {
  const w = canvas.width, h = canvas.height;
  if (video.srcObject) {
    ctx.save();
    ctx.scale(-1, 1); // mirror, so moving right moves right on screen
    ctx.drawImage(video, -w, 0, w, h);
    ctx.restore();
  } else { // the recorded sample has no picture, only the hand
    ctx.fillStyle = "#11100f";
    ctx.fillRect(0, 0, w, h);
  }
  const leading = composer.leading();
  for (const hand of hands) {
    skeleton(hand.pts);
    handLabel(hand.pts, hand, leading?.split("+").includes(hand.label));
  }
  drawTrail();
  $("status").hidden = !recording;
  if (recording) $("status").textContent = now < recording.from ? `Get ready: ${recording.label}` : `Recording ${recording.label}: ${recording.count} of ${TARGET}`;
}

/** Runs on every analysed camera frame. */
function update(result, now) {
  const w = canvas.width, h = canvas.height;
  if (now - lastResult < 500) pace += (now - lastResult - pace) * 0.2; // a longer gap is a pause, not the pace
  lastResult = now;
  Object.assign(composer, holdFor(pace));
  hands = result.landmarks.map((lm, i) => {
    const pts = toPixels(lm, w, h);
    const shape = handShape(pts);
    return { pts, shape, ...handSign(classify(signModel, shape), result.gestures[i], models.sign.labels) };
  }).sort((a, b) => a.pts[0][0] - b.pts[0][0]); // left to right: the tracker's own order can swap between frames

  frameNo++;
  if (recording && now > recording.from && frameNo % 2 === 0) { // every other frame, for variety
    if (recording.label === REST) hands.forEach((hand) => recordSample(hand.shape)); // either hand can rest
    else if (hands.length === 1) recordSample(hands[0].shape);
  }

  seen = pickSign(hands, phrases);
  let typed = seen?.label ?? null;
  const pointing = typed === POINT;
  trail.push(pointing ? seen.hand.pts[INDEX_TIP] : [0, 0]);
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
  if (!recording) composer.update(typed, seen?.confidence ?? 0); // no typing while recording samples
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
  const nice = (name) => name.replace("+", " and ");
  const text = recording ? (recording.label !== REST && hands.length > 1 ? "Show just one hand to record" : `Recording ${recording.label}. Typing is paused.`)
    : !seen ? "Show your hand to the camera"
    : (leading ?? seen.label) === REST ? "Hand at rest. Nothing is typed."
    : !leading ? `Not sure yet: ${nice(seen.label)} ${Math.round(seen.confidence * 100)}%. Face your palm to the camera and hold still.`
    : !phrase ? `${nice(leading)} types nothing`
    : !composer.armed && composer.last === leading ? `Typed "${phrase.trim() || "space"}". Drop your hand to type it again.`
    : `Hold it: ${nice(leading)} types "${phrase.trim() || "space"}"`;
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

// a model trained on older data reads strangers worse and does not know a resting hand: use the new one (samples are kept)
function dropOutdated(data) {
  if (!data.model || data.model.version === models.sign.version) return false;
  delete data.model;
  delete data.recall;
  return true;
}

/** Saved phrases, plus the ready-made gestures' phrases for anyone who saved before they existed. */
function withDefaults(data) {
  if (!data.phrases) return { ...defaults };
  return { ...(data.gestures ? {} : EXTRA_PHRASES), ...data.phrases };
}

function savePhrases() {
  saved.phrases = { ...phrases };
  saved.gestures = true;
  save();
}

function builtIn(label) { return models.sign.labels.includes(label); }
function usable(label) { return signModel.labels.includes(label) || READY.includes(label); } // can be recognised now
function allLabels() { // Rest sits after the signs that type
  const names = new Set([...models.sign.labels.filter((l) => l !== REST), ...READY, REST, ...signModel.labels, ...Object.keys(saved.samples ?? {})]);
  return [...names];
}

function renderSigns() {
  $("signs").innerHTML = Object.entries(phrases)
    .filter(([sign]) => sign.split(":")[0].split("+").every(usable))
    .map(([sign, text]) => `<li data-sign="${escape(sign)}">${handIcon(sign)}<span class="phrase">${escape(text.trim() || "space")}</span><span class="name">${escape(sign.replace(":", ", moving ").replace("+", " + "))}</span></li>`)
    .join("");
}

function row(label, name, phraseCell, samples, read, buttons) {
  return `<tr data-label="${escape(label)}">
      <td><span class="sign-name">${handIcon(label)}${name}</span></td>
      <td>${phraseCell}</td>
      <td class="num">${samples}</td>
      <td class="num">${read}</td>
      <td>${buttons}</td>
    </tr>`;
}

function renderTable() {
  const muted = (text, title) => `<span class="muted"${title ? ` title="${title}"` : ""}>${text}</span>`;
  const input = (label) => `<input aria-label="What ${escape(label)} types" value="${escape(phrases[label] ?? "")}" placeholder="Types nothing" maxlength="60">`;
  const remove = ' <button class="btn small" data-act="delete" type="button">Delete</button>';
  const single = allLabels().map((label) => {
    const n = saved.samples?.[label]?.length ?? 0;
    const r = saved.recall?.[label];
    const read = signModel.labels.includes(label) ? (r == null ? muted("–", "Shown after you train in this browser") : `${Math.round(r * 100)}%`)
      : READY.includes(label) ? muted("Built in") : muted("Train to use");
    const mine = !builtIn(label) && !READY.includes(label) && label !== REST;
    return row(label, `${escape(label)}${mine ? ` ${muted("yours")}` : ""}`,
      label === REST ? muted("Never types. If your relaxed hand still types, record it here, then Train.") : input(label),
      n || muted("0"), read,
      `<button class="btn small" data-act="more" type="button">${n ? "Record more" : "Record"}</button>${mine || (n && (READY.includes(label) || label === REST)) ? remove : ""}`);
  });
  const pairs = Object.keys(phrases).filter((k) => k.includes("+"))
    .map((k) => row(k, `${escape(k.replace("+", " + "))} ${muted("both hands")}`, input(k), "", "", remove));
  $("signRows").innerHTML = [...single, ...pairs].join("");

  const options = allLabels().filter((l) => l !== REST && usable(l)).map((l) => `<option>${escape(l)}</option>`).join("");
  $("pairA").innerHTML = $("pairB").innerHTML = options;
}

$("signRows").addEventListener("input", (e) => {
  const label = e.target.closest("tr").dataset.label;
  if (e.target.value.trim()) phrases[label] = e.target.value;
  else delete phrases[label]; // an empty phrase means the sign types nothing
  savePhrases();
  renderSigns();
});

$("signRows").addEventListener("click", (e) => {
  const act = e.target.dataset.act;
  if (!act) return;
  const label = e.target.closest("tr").dataset.label;
  if (act === "more") return record(label);
  const pair = label.includes("+"), keeps = READY.includes(label) || label === REST; // these rows stay: only samples go
  if (!confirm(pair ? `Delete the two-hand sign ${label.replace("+", " + ")}?` : `Delete ${keeps ? "your samples of " : ""}${label}${keeps ? "" : " and its recorded samples"}? This cannot be undone.`)) return;
  if (saved.samples) delete saved.samples[label];
  if (!keeps) {
    // a sign that goes away takes its two-hand signs with it
    for (const key of Object.keys(phrases)) if (key === label || (!pair && key.split("+").includes(label))) delete phrases[key];
  }
  savePhrases();
  renderSigns();
  renderTable();
  if (signModel.labels.includes(label)) $("trainText").textContent = `Train again to take ${label} out of the model.`;
});

$("newPair").addEventListener("submit", (e) => {
  e.preventDefault();
  phrases[pairKey($("pairA").value, $("pairB").value)] = $("pairPhrase").value;
  savePhrases();
  $("pairPhrase").value = "";
  renderSigns();
  renderTable();
});

$("newSign").addEventListener("submit", (e) => {
  e.preventDefault();
  const label = $("newName").value.trim(), phrase = $("newPhrase").value;
  if (/[:+]/.test(label)) return ($("trainText").textContent = "A sign name cannot contain : or +.");
  if (allLabels().includes(label)) return ($("trainText").textContent = `${label} already exists. Use Record on its row.`);
  phrases[label] = phrase;
  savePhrases();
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
  if (!recording) return; // the other hand may have just completed the set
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
    signModel = { labels, layers: fit.layers, version: models.sign.version };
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
    Object.assign(phrases, withDefaults(data));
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
  if (!confirm("Remove your signs, samples and phrases, and go back to the original signs?")) return;
  localStorage.removeItem(STORE);
  saved = {};
  Object.keys(phrases).forEach((k) => delete phrases[k]);
  Object.assign(phrases, defaults);
  signModel = models.sign;
  renderSigns();
  renderTable();
  $("trainText").textContent = "Back to the original signs.";
});
if (outdated) $("trainText").textContent = "The sign model was updated. If you added your own signs, press Train to bring them back.";
