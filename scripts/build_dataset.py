"""Merge the labeled TAKI annotation tasks into one YOLO train/val dataset.

Reads the untouched original annotation tasks from data/_original_label_tasks/
and writes a clean, deduped, train/val-split dataset to data/dataset/.

Rules:
  - Only include an image if it has a matching label .txt (skip unlabeled).
  - Dedupe by image stem across tasks (priority = listed order in SOURCES);
    a copy that has a label always wins over one that doesn't.
  - Normalize image extension to .jpg.
  - Deterministic 80/20 train/val split (seeded shuffle), so reruns are stable.

Run from the repo root:
    python scripts/build_dataset.py
"""
import os
import random
import shutil
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
ORIG = os.path.join(DATA, "_original_label_tasks")

# Annotation tasks in priority order. Add new task folders here and rerun.
SOURCES = [
    os.path.join(ORIG, "smaller taki dataset"),
    os.path.join(ORIG, "smaller taki dataset 2"),
    os.path.join(ORIG, "smaller taki dataset 3"),
]
OUT = os.path.join(DATA, "dataset")
VAL_FRAC = 0.20
SEED = 42

IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_images(d):
    out = {}
    for p in glob(os.path.join(d, "images", "*")):
        if p.endswith(IMG_EXTS):
            out[os.path.splitext(os.path.basename(p))[0]] = p
    return out


def find_labels(d):
    """stem -> label path. Labels may live in labels/ or labels/train/."""
    out = {}
    for p in glob(os.path.join(d, "labels", "**", "*.txt"), recursive=True):
        out[os.path.splitext(os.path.basename(p))[0]] = p
    return out


def main():
    chosen = {}
    for d in SOURCES:
        imgs = find_images(d)
        lbls = find_labels(d)
        for stem, img_path in imgs.items():
            if stem not in lbls or stem in chosen:
                continue  # skip unlabeled, and keep higher-priority duplicate
            chosen[stem] = (img_path, lbls[stem])

    stems = sorted(chosen)  # sort then seeded shuffle => reproducible
    random.seed(SEED)
    random.shuffle(stems)

    n_val = max(1, round(len(stems) * VAL_FRAC))
    val_stems = set(stems[:n_val])

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)

    counts = {"train": 0, "val": 0}
    for stem in stems:
        split = "val" if stem in val_stems else "train"
        img_path, lbl_path = chosen[stem]
        shutil.copy(img_path, os.path.join(OUT, "images", split, stem + ".jpg"))
        shutil.copy(lbl_path, os.path.join(OUT, "labels", split, stem + ".txt"))
        counts[split] += 1

    print(f"total labeled+deduped images: {len(stems)}")
    print(f"  train: {counts['train']}")
    print(f"  val:   {counts['val']}")
    print(f"output: {OUT}")


if __name__ == "__main__":
    main()
