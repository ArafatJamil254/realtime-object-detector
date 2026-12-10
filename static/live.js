/* Live webcam detection.
 *
 * The camera belongs to the browser, not the server, so the page
 * grabs a frame from the webcam, sends it to /detect_frame, and
 * shows the annotated frame the server sends back. About one frame
 * a second — the model is fast, but sending a photo and waiting for
 * an answer takes a moment, so we never send a new frame while one
 * is still being checked.
 */

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const resultImg = document.getElementById("result");
const statusEl = document.getElementById("status");
const foundEl = document.getElementById("found");
const foundHeading = document.getElementById("foundHeading");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const confSlider = document.getElementById("conf");
const confValue = document.getElementById("confValue");

let stream = null;
let timer = null;
let busy = false;

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

async function sendFrame() {
  if (busy || !stream) return;
  busy = true;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const frame = canvas.toDataURL("image/jpeg", 0.8);
  try {
    const res = await fetch("/detect_frame", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image: frame, conf: confSlider.value}),
    });
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = "Detection failed: " + (data.error || res.status);
      return;
    }
    resultImg.src = "data:image/jpeg;base64," + data.image;
    resultImg.style.display = "";
    foundHeading.style.display = "";
    foundEl.innerHTML = "";
    if (data.detections.length === 0) {
      foundEl.innerHTML = "<li>Nothing found in this frame.</li>";
    }
    for (const d of data.detections) {
      const li = document.createElement("li");
      li.textContent = d.label + " — " + Math.round(d.confidence * 100) + "%";
      foundEl.appendChild(li);
    }
    statusEl.textContent = "Live — " + data.detections.length +
      " object(s) in the last frame (" + data.took_ms + " ms).";
  } catch (e) {
    statusEl.textContent = "Could not reach the server (" + e + ").";
  } finally {
    busy = false;
  }
}

startBtn.addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    statusEl.textContent = "This browser does not support webcam access.";
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({video: true});
  } catch (e) {
    statusEl.textContent = "Could not open the camera (" + e.name +
      "). Allow camera access and try again.";
    return;
  }
  video.srcObject = stream;
  video.style.display = "";
  startBtn.disabled = true;
  stopBtn.disabled = false;
  statusEl.textContent = "Camera on — detecting…";
  timer = setInterval(sendFrame, 700);
});

stopBtn.addEventListener("click", () => {
  if (timer) clearInterval(timer);
  timer = null;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  video.style.display = "none";
  startBtn.disabled = false;
  stopBtn.disabled = true;
  statusEl.textContent = "Camera is off. Press \"Start camera\" to go again.";
});
