// Runs the hand tracker off the page's main thread (see tracker.js).
import { createRecognizer, read } from "./tracker.js";

let recognizer;
onmessage = async ({ data }) => {
  try {
    if (data.load) {
      recognizer = await createRecognizer(true);
      postMessage({ ready: true });
    } else {
      const result = read(recognizer, data.bitmap, data.time);
      data.bitmap.close();
      postMessage({ result });
    }
  } catch (err) {
    postMessage({ error: err.message });
  }
};
