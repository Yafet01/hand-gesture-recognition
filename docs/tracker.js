// Hand tracking with MediaPipe's Gesture Recognizer (21 landmarks and a ready-made gesture per hand).
// It runs in a Web Worker so the page stays smooth, and on the page itself if the worker cannot start.
import { FilesetResolver, GestureRecognizer } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

export async function createRecognizer(inModule) {
  const vision = await FilesetResolver.forVisionTasks(WASM, inModule); // a module worker needs the module build
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try {
    return await GestureRecognizer.createFromOptions(vision, options("GPU"));
  } catch {
    return GestureRecognizer.createFromOptions(vision, options("CPU")); // no usable GPU in this browser
  }
}

/** One frame as plain data, so it can be posted between threads. */
export function read(recognizer, source, time) {
  const { landmarks, gestures } = recognizer.recognizeForVideo(source, time);
  return { landmarks, gestures: gestures.map(([g]) => g && { categoryName: g.categoryName, score: g.score }) };
}

/** Resolves to { where, detect(video, time) }. Only one detect may be waiting at a time. */
export async function loadTracker() {
  try {
    return await inWorker();
  } catch (err) {
    console.warn("Hand tracking runs on the page, not in a worker:", err.message);
    const recognizer = await createRecognizer(false);
    return { where: "page", detect: async (video, time) => read(recognizer, video, time) };
  }
}

function inWorker() {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    let waiting = null;
    const fail = (message) => {
      (waiting?.reject ?? reject)(new Error(message || "the tracking worker failed"));
      waiting = null;
    };
    const detect = async (video, time) => {
      const bitmap = await createImageBitmap(video);
      return new Promise((res, rej) => {
        waiting = { resolve: res, reject: rej };
        worker.postMessage({ bitmap, time }, [bitmap]);
      });
    };
    worker.onerror = (e) => fail(e.message);
    worker.onmessage = ({ data }) => {
      if (data.ready) resolve({ where: "worker", detect });
      else if (data.result) { waiting?.resolve(data.result); waiting = null; }
      else fail(data.error);
    };
    worker.postMessage({ load: true });
  });
}
