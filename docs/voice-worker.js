// The natural voice: Kokoro, a small speech model that runs on this device, off the page's main thread.
// The first use downloads about 92 MB; the browser keeps it.
import { KokoroTTS } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm";

let model;
const load = () => KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
  dtype: "q8", device: "wasm",
  progress_callback: (p) => { if (p.status === "progress" && p.file.endsWith(".onnx")) postMessage({ progress: p.progress }); },
});

onmessage = async ({ data: text }) => {
  try {
    model ??= load();
    const audio = await (await model).generate(text, { voice: "af_heart" });
    postMessage({ text, audio: audio.toBlob() });
  } catch (err) {
    model = undefined; // a failed download can be tried again
    postMessage({ error: err.message });
  }
};
