"""Flask app. Home page plus upload a photo and get the objects in it.

Run with: python app/main.py
Then open http://127.0.0.1:5000 and upload a photo.
"""

import base64
import io
import os
import secrets
import sys
import time
from pathlib import Path

# running as `python app/main.py` does not put the project root on the
# path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, jsonify, render_template, request
from PIL import Image

from model.detect import MODELS, annotate_image, detect_image

BASE = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE / "static" / "uploads"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}

app = Flask(__name__,
            template_folder=str(BASE / "templates"),
            static_folder=str(BASE / "static"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/detect_frame", methods=["POST"])
def detect_frame():
    """One webcam frame in, detections plus an annotated frame out.

    The page sends JSON: {"image": "data:image/jpeg;base64,...",
    "conf": 0.25}. The answer is JSON with the detections, the
    annotated frame as base64 JPEG, and how long detection took.
    Frames are shrunk to 640 px wide first — the model is just as
    accurate on a small frame and much faster.
    """
    data = request.get_json(silent=True) or {}
    if "image" not in data:
        return jsonify({"error": "No image in the request."}), 400

    try:
        raw = data["image"].split(",", 1)[1]
        image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception:
        return jsonify({"error": "That did not look like an image."}), 400

    try:
        conf = float(data.get("conf", 0.25))
    except (TypeError, ValueError):
        conf = 0.25
    conf = min(0.9, max(0.1, conf))

    image.thumbnail((640, 640))
    started = time.time()
    try:
        detections = detect_image(image, conf=conf)
    except Exception as e:
        return jsonify({"error": f"Detection failed ({e})."}), 500
    took_ms = int((time.time() - started) * 1000)

    annotated = annotate_image(image, detections)
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=80)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    return jsonify({
        "detections": detections,
        "image": encoded,
        "took_ms": took_ms,
    })


@app.route("/detect", methods=["GET", "POST"])
def detect():
    if request.method == "GET":
        return render_template("index.html")

    if "photo" not in request.files:
        return render_template("index.html", error="No file was chosen.")
    file = request.files["photo"]
    if file.filename == "":
        return render_template("index.html", error="No file was chosen.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return render_template("index.html",
                               error="Please upload a .jpg or .png photo.")

    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return render_template("index.html",
                               error="That file does not look like an image.")

    # which model: "general" or "pothole". Anything else falls back
    # to the general model.
    model_name = request.form.get("model", "general")
    if model_name not in MODELS:
        model_name = "general"
    weights_name = MODELS[model_name][0].name

    try:
        detections = detect_image(image, model_name=model_name)
    except Exception as e:
        return render_template(
            "index.html",
            error=f"Detection failed ({e}). The model file "
                  f"({weights_name}) downloads on first use, so check "
                  "your connection and try again.")

    annotated = annotate_image(image, detections)
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    saved_name = secrets.token_hex(6) + ext
    annotated.save(UPLOAD_FOLDER / saved_name)

    return render_template("result.html",
                           image_file=saved_name,
                           detections=detections,
                           model_label=MODELS[model_name][1])


if __name__ == "__main__":
    # PORT comes from the host in production (Render, Docker, etc),
    # 5000 is the local default. Debug is off unless FLASK_DEBUG=1.
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
