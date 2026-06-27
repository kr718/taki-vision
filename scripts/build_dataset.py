"""Merge the labeled TAKI annotation tasks into one YOLO train/val dataset.

Reads the untouched original annotation tasks from data/_original_label_tasks/
and writes a clean, deduped, train/val-split dataset to data/dataset/.

Split policy (validate on the new, well-separated cards so eval is presentable):
  - VAL is drawn ONLY from the VAL_POOL sources (the newer sets where cards are
    spread out). It's VAL_FRAC of the WHOLE dataset, sampled from that pool.
  - Everything else -- all TRAIN_ONLY sources plus the rest of the pool -- is
    training data.

Other rules:
  - Only include an image if it has a matching label .txt (skip unlabeled).
  - Dedupe by image stem across tasks; a labeled copy wins. (Sets are disjoint
    today, so this is just a safety net.)
  - Normalize image extension to .jpg.
  - Deterministic, seeded shuffle so reruns are stable.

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

# Always-train sources: the original close/overlapping-card tasks. They teach
# "what a card looks like" but are never used for evaluation.
TRAIN_ONLY = [
    os.path.join(ORIG, "smaller taki dataset"),
    os.path.join(ORIG, "smaller taki dataset 2"),
    os.path.join(ORIG, "smaller taki dataset 3"),
]
# Val-eligible sources: the newer, well-separated sets. VAL is sampled from here.
VAL_POOL = [
    os.path.join(ORIG, "dvir taki"),
    os.path.join(ORIG, "kfir taki"),
]

OUT = os.path.join(DATA, "dataset")
VAL_FRAC = 0.20   # fraction of the WHOLE dataset to hold out for validation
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


def collect(sources, chosen, pool_stems=None):
    """Add labeled, deduped (img, label) pairs from `sources` into `chosen`.

    If pool_stems is not None, record each added stem there (marks val-eligible).
    """
    for d in sources:
        imgs = find_images(d)
        lbls = find_labels(d)
        for stem, img_path in imgs.items():
            if stem not in lbls or stem in chosen:
                continue  # skip unlabeled / keep first (higher-priority) copy
            chosen[stem] = (img_path, lbls[stem])
            if pool_stems is not None:
                pool_stems.add(stem)


def main():
    chosen = {}
    val_pool = set()
    collect(TRAIN_ONLY, chosen)                 # train-only
    collect(VAL_POOL, chosen, pool_stems=val_pool)  # val-eligible

    total = len(chosen)
    n_val = max(1, round(total * VAL_FRAC))

    pool = sorted(val_pool)            # sort then seeded shuffle => reproducible
    random.seed(SEED)
    random.shuffle(pool)
    if n_val > len(pool):
        raise ValueError(
            f"want {n_val} val images but the new-set pool only has {len(pool)}"
        )
    val_stems = set(pool[:n_val])

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)

    counts = {"train": 0, "val": 0}
    for stem, (img_path, lbl_path) in chosen.items():
        split = "val" if stem in val_stems else "train"
        shutil.copy(img_path, os.path.join(OUT, "images", split, stem + ".jpg"))
        shutil.copy(lbl_path, os.path.join(OUT, "labels", split, stem + ".txt"))
        counts[split] += 1

    print(f"total labeled+deduped images: {total}")
    print(f"  train: {counts['train']}  (all old + rest of new sets)")
    print(f"  val:   {counts['val']}  (sampled from new sets only)")
    print(f"output: {OUT}")


if __name__ == "__main__":
    main()
