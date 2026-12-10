"""Flask app. Home page plus upload a photo and get the objects in it.

Run with: python app/main.py
Then open http://127.0.0.1:5000 and upload a photo.
"""

import os
import secrets
import sys
from pathlib import Path

# running as `python app/main.py` does not put the project root on the
# path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, render_template, request
from PIL import Image

from model.detect import WEIGHTS, annotate_image, detect_image

BASE = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE / "static" / "uploads"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}

app = Flask(__name__,
            template_folder=str(BASE / "templates"),
            static_folder=str(BASE / "static"))


@app.route("/")
def home():
    return render_template("index.html")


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

    try:
        detections = detect_image(image)
    except Exception as e:
        return render_template(
            "index.html",
            error=f"Detection failed ({e}). The model file "
                  f"({WEIGHTS.name}) downloads on first use, so check "
                  "your connection and try again.")

    annotated = annotate_image(image, detections)
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    saved_name = secrets.token_hex(6) + ext
    annotated.save(UPLOAD_FOLDER / saved_name)

    return render_template("result.html",
                           image_file=saved_name,
                           detections=detections)


if __name__ == "__main__":
    # PORT comes from the host in production (Render, Docker, etc),
    # 5000 is the local default. Debug is off unless FLASK_DEBUG=1.
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
