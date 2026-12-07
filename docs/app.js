import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import { classify, Composer, handShape, motionShape, toPixels } from "./gesture.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const TRAIL = 16;          // fingertip positions the motion classifier reads
const POINT = "Point";     // the sign whose fingertip is tracked for motion
const INDEX_TIP = 8;
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const TIPS = new Set([4, 8, 12, 16, 20]);
const GREEN = "#5ac85a", INK = "#f5f5f5", PANEL = "#1d1c1a", MUTED = "#969696";

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");

const [models, phrases] = await Promise.all(["models.json", "phrases.json"].map((f) => fetch(f).then((r) => r.json())));
const composer = new Composer(phrases);
const trail = [], motionVotes = [];
let landmarker, handSeen = false, fps = 0, last = performance.now();

$("signs").innerHTML = Object.entries(phrases)
  .map(([sign, text]) => `<li data-sign="${sign}"><span>${sign.replace(":", ", moving ")}</span><span class="phrase">${text.trim() || "space"}</span></li>`)
  .join("");

$("startBtn").addEventListener("click", start);
$("backBtn").addEventListener("click", () => { composer.backspace(); render(); });
$("clearBtn").addEventListener("click", () => { composer.clear(); render(); });
$("copyBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(composer.message);
  $("copyBtn").textContent = "Copied";
  setTimeout(() => ($("copyBtn").textContent = "Copy"), 1500);
});
addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea")) return;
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
    $("status").hidden = false;
    requestAnimationFrame(frame);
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

function frame(now) {
  const w = canvas.width, h = canvas.height;
  const result = landmarker.detectForVideo(video, now);

  ctx.save();
  ctx.scale(-1, 1); // mirror, so moving right moves right on screen
  ctx.drawImage(video, -w, 0, w, h);
  ctx.restore();

  let typed = null, conf = 0, pointing = false;
  result.landmarks.forEach((lm, i) => {
    const pts = toPixels(lm, w, h);
    const sign = classify(models.sign, handShape(pts));
    if (i === 0) { // the first hand drives typing and motion
      [typed, conf] = [sign.label, sign.confidence];
      pointing = sign.label === POINT;
      trail.push(pointing ? pts[INDEX_TIP] : [0, 0]);
    }
    skeleton(pts);
    handLabel(pts, sign, i === 0 && composer.leading() === sign.label);
  });
  handSeen = result.landmarks.length > 0;
  if (!handSeen) trail.push([0, 0]);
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
  composer.update(typed, conf);
  drawTrail();

  fps = 0.9 * fps + 0.1 * (1000 / Math.max(now - last, 1));
  last = now;
  $("status").textContent = `${fps.toFixed(0)} fps`;
  render();
  requestAnimationFrame(frame);
}

function render() {
  const msg = composer.message, leading = composer.leading();
  $("message").innerHTML = msg ? escape(msg) : '<span class="placeholder">Hold a sign to type</span>';
  $("holdBar").style.width = `${composer.progress() * 100}%`;
  const phrase = leading && phrases[leading];
  $("next").textContent = !handSeen && landmarker ? "Show your hand to the camera"
    : phrase !== undefined && phrase !== null && composer.progress() > 0 ? `Hold it: ${leading} types "${phrase.trim() || "space"}"`
    : " ";
  for (const li of $("signs").children) li.classList.toggle("active", li.dataset.sign === leading);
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
  return s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}
