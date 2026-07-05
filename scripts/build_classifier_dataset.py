"""Auto-label card crops for the classifier using the trained detector.

Input:  a folder-per-class photo dump (e.g. ~/Documents/yolo/Smalim2/) where
        every photo in <class>/ contains one or more cards of that SAME type.
Output: data/classifier/{train,val}/<class>/*.jpg — cropped single cards,
        the layout ultralytics classification training expects.

How: run the Phase-1 detector on each photo, keep every `card` box above
--conf, crop it (with a small margin), and label the crop by its source
folder. No hand-labeling needed.

Anti-leakage: the train/val split happens per SOURCE PHOTO, not per crop —
crops from one photo are near-duplicates, so splitting them across train and
val would inflate validation accuracy.

Run from the repo root:
    python scripts/build_classifier_dataset.py --src ~/Documents/yolo/Smalim2
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from glob import glob

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detection import Detector

IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def photos_by_class(src: str) -> dict[str, list[str]]:
    """class name -> list of photo paths, skipping macOS ._ metadata files."""
    out: dict[str, list[str]] = {}
    for class_dir in sorted(glob(os.path.join(src, "*/"))):
        cls = os.path.basename(class_dir.rstrip("/"))
        photos = [
            p
            for p in glob(os.path.join(class_dir, "*"))
            if p.endswith(IMG_EXTS) and not os.path.basename(p).startswith("._")
        ]
        if photos:
            out[cls] = sorted(photos)
    return out


def crop_with_margin(img, xyxy, margin: float):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = xyxy
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="folder-per-class photo dump")
    p.add_argument("--out", default="data/classifier", help="output dataset root")
    p.add_argument("--weights", default="models/yolo.pt", help="detector weights")
    p.add_argument("--conf", type=float, default=0.5, help="min detection confidence")
    p.add_argument("--margin", type=float, default=0.05, help="crop margin (fraction)")
    p.add_argument("--val-frac", type=float, default=0.2, help="val fraction (by photo)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    src = os.path.expanduser(args.src)
    classes = photos_by_class(src)
    if not classes:
        raise SystemExit(f"no class folders with images found under {src!r}")

    detector = Detector(model_path=args.weights, conf=args.conf)

    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    rng = random.Random(args.seed)
    grand = {"train": 0, "val": 0}
    no_dets: list[str] = []

    for cls, photos in classes.items():
        # split photos (not crops) so near-duplicate crops never straddle the split
        photos = photos[:]
        rng.shuffle(photos)
        n_val = max(1, round(len(photos) * args.val_frac))
        split_of = {ph: ("val" if i < n_val else "train") for i, ph in enumerate(photos)}

        counts = {"train": 0, "val": 0}
        for photo in photos:
            img = cv2.imread(photo)
            if img is None:
                print(f"  WARN unreadable: {photo}")
                continue
            cards = [d for d in detector.detect(img) if d["cls"] == "card"]
            if not cards:
                no_dets.append(photo)
                continue
            split = split_of[photo]
            stem = os.path.splitext(os.path.basename(photo))[0]
            out_dir = os.path.join(args.out, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for i, d in enumerate(cards):
                crop = crop_with_margin(img, d["xyxy"], args.margin)
                if crop is None:
                    continue
                path = os.path.join(out_dir, f"{stem}_{i:02d}.jpg")
                if not cv2.imwrite(path, crop):
                    raise IOError(f"cv2.imwrite failed for {path!r}")
                counts[split] += 1
        grand["train"] += counts["train"]
        grand["val"] += counts["val"]
        print(f"  {cls}: {len(photos)} photos -> {counts['train']} train / {counts['val']} val crops")

    print(f"\nTOTAL crops: {grand['train']} train / {grand['val']} val")
    if no_dets:
        print(f"photos with NO card detected (review these): {len(no_dets)}")
        for ph in no_dets[:10]:
            print(f"  {ph}")
    print(f"output: {args.out}")


if __name__ == "__main__":
    main()
