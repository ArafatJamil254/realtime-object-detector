"""Split the pothole dataset into train/val for YOLO training.

Source: "Pothole Detection Dataset", Chitale et al., IVCNZ 2020
(1,243 images, YOLO labels, single class: pothole).
The raw files live flat in data/pothole/Pothole Dataset/ as
img-N.jpg + img-N.txt pairs. This script copies them into the
YOLO layout data/pothole/images/{train,val} and
data/pothole/labels/{train,val}, 80/20 split, seed 42.

Run from the project root:  python scripts/split_pothole.py
"""

import random
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data" / "pothole" / "Pothole Dataset"
OUT = BASE / "data" / "pothole"

SEED = 42
VAL_FRAC = 0.20


def main():
    images = sorted(SRC.glob("*.jpg"))
    assert len(images) == 1243, f"expected 1243 images, got {len(images)}"
    for img in images:
        assert (SRC / (img.stem + ".txt")).exists(), f"no label for {img}"

    rng = random.Random(SEED)
    rng.shuffle(images)
    n_val = int(len(images) * VAL_FRAC)
    val, train = images[:n_val], images[n_val:]

    for split, files in (("train", train), ("val", val)):
        for sub in ("images", "labels"):
            d = OUT / sub / split
            d.mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, OUT / "images" / split / img.name)
            shutil.copy2(SRC / (img.stem + ".txt"),
                         OUT / "labels" / split / (img.stem + ".txt"))

    print(f"train: {len(train)} images, val: {len(val)} images")
    print("split done")


if __name__ == "__main__":
    main()
