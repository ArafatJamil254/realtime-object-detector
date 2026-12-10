"""YOLOv8 object detection. Two models:

- "general": pretrained yolov8n on COCO, 80 everyday classes. The
  weights file is small (about 6 MB). The first time it loads it
  downloads from Ultralytics and saves it under model/. If you
  delete it, it just downloads again.
- "pothole": my own model, fine-tuned from yolov8n on 1,243 pothole
  photos (see "Step 4" in the README). Weights are model/pothole.pt,
  committed in this repo. mAP50 0.689 on held-out photos, while the
  general model scores 0.002 — it has no pothole class.

Run a quick check from the project root:
    python -m model.detect data/sample/dog.jpg
    python -m model.detect data/web_pothole/big.jpg --model pothole
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent.parent
WEIGHTS = BASE / "model" / "yolov8n.pt"

# name -> (weights file, label shown on the site)
MODELS = {
    "general": (BASE / "model" / "yolov8n.pt",
                "General — 80 everyday things"),
    "pothole": (BASE / "model" / "pothole.pt",
                "Pothole detector — trained by me"),
}

# only keep boxes the model is at least this sure about
CONF = 0.25

_models = {}


def load_model(name="general"):
    """Load a model once, then reuse it for every image.

    Unknown names fall back to the general model.
    """
    if name not in MODELS:
        name = "general"
    if name not in _models:
        from ultralytics import YOLO
        _models[name] = YOLO(str(MODELS[name][0]))
    return _models[name]


def detect_image(image, conf=CONF, model_name="general"):
    """Run detection on a PIL image (or a path to one).

    Returns a list of dicts, one per box:
    {"label": str, "confidence": float, "box": [x1, y1, x2, y2]}
    Boxes are in pixels, in the original image's size.
    """
    model = load_model(model_name)
    results = model.predict(image, conf=conf, verbose=False)
    detections = []
    for result in results:
        for box in result.boxes:
            detections.append({
                "label": model.names[int(box.cls)],
                "confidence": float(box.conf),
                "box": [int(v) for v in box.xyxy[0].tolist()],
            })
    return detections


def annotate_image(image, detections):
    """Draw the boxes and labels on a copy of the image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        label = f"{d['label']} {d['confidence']:.0%}"
        draw.rectangle([x1, y1, x2, y2], outline="#33566e", width=3)
        text_box = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([text_box[0], text_box[1] - 2,
                        text_box[2] + 4, text_box[3] + 2],
                       fill="#33566e")
        draw.text((x1 + 2, y1 - 2), label, fill="white", font=font)
    return annotated


def main():
    if len(sys.argv) < 2:
        print("usage: python -m model.detect <image> [--save out.jpg]")
        return 1
    path = Path(sys.argv[1])
    save_to = None
    if "--save" in sys.argv:
        save_to = Path(sys.argv[sys.argv.index("--save") + 1])
    model_name = "general"
    if "--model" in sys.argv:
        model_name = sys.argv[sys.argv.index("--model") + 1]

    image = Image.open(path).convert("RGB")
    detections = detect_image(image, model_name=model_name)
    if not detections:
        print(f"{path}: nothing found")
    for d in detections:
        print(f"{path}: {d['label']} {d['confidence']:.1%} "
              f"box={d['box']}")
    if save_to:
        annotate_image(image, detections).save(save_to)
        print(f"saved annotated image to {save_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
