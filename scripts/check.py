"""Run detection on the sample photos and print what was found.

The sample photos are ordinary web photos (not a dataset) kept in
data/sample/ — a street scene, a dog, and a cyclist. They are not in
git. This script is only a quick check that the model works.

Run from the project root:
    python scripts/check.py
"""

import sys
from pathlib import Path

# running as `python scripts/check.py` does not put the project root
# on the path, so add it here to import the model package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from model.detect import annotate_image, detect_image

BASE = Path(__file__).resolve().parent.parent
SAMPLES = BASE / "data" / "sample"
OUT = SAMPLES / "annotated"


def main():
    photos = sorted(SAMPLES.glob("*.jpg"))
    if not photos:
        print(f"no sample photos in {SAMPLES}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        image = Image.open(photo).convert("RGB")
        detections = detect_image(image)
        print(f"\n{photo.name}: {len(detections)} object(s)")
        if not detections:
            print("  nothing found")
        for d in detections:
            print(f"  {d['label']} {d['confidence']:.1%}")
        annotated = annotate_image(image, detections)
        annotated.save(OUT / photo.name)
        print(f"  annotated copy saved to {OUT / photo.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
