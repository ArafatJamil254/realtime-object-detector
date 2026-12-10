"""Fine-tune YOLOv8n on the pothole dataset.

Starts from the COCO-pretrained yolov8n.pt (which has no pothole
class) and trains it to find potholes. Run from the project root:

    python model/train_pothole.py [--epochs 30] [--imgsz 640]

Weights go to runs/pothole/weights/best.pt. Copy the best weights to
model/pothole.pt when you are happy with them.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")  # COCO-pretrained, auto-downloads
    model.train(
        data=str(BASE / "data" / "pothole" / "pothole.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=10,
        project=str(BASE / "runs"),
        name="pothole",
        exist_ok=True,
        verbose=True,
    )

    best = BASE / "runs" / "pothole" / "weights" / "best.pt"
    print(f"best weights: {best} ({best.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
