"""Lighting normalization for TAKI frames — EXPERIMENT, not used by the pipeline.

The video is shot on a brown wooden table under varied lighting, which washes out
the white cards inconsistently. CLAHE (Contrast Limited Adaptive Histogram
Equalization) on the L channel of LAB evens out local brightness without blowing
out colors — this is the cleanest of the classical-CV experiments (see lab.py).

WHY IT WAS RETIRED (kept here for the writeup):
  YOLO already scales pixels to 0-1 internally and applies heavy photometric
  augmentation during training (HSV hue/saturation/value jitter, brightness and
  contrast shifts), so it learns lighting invariance from the raw frames on its
  own. Adding CLAHE only at inference would shift the pixel distribution away
  from what the model trained on (train/inference mismatch) and *hurt* detection.
  To use it safely you'd have to apply it to the training images too. Empirically
  the raw-frame model already reaches mAP50 ~0.99, so CLAHE was unnecessary.
  We removed the --preprocess flag from main.py and archived this module here.

Usage (standalone, if you want to demo the effect for the report):
    from experiments.preprocess import normalize_lighting
    out = normalize_lighting(frame)            # BGR in, BGR out, same shape
"""
from __future__ import annotations

import cv2


def normalize_lighting(
    img,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (8, 8),
):
    """Even out lighting via CLAHE on the L channel of LAB.

    Args:
        img:            BGR image (H, W, 3) as returned by cv2.imread / VideoCapture.
        clip_limit:     CLAHE contrast cap; higher = stronger local contrast.
        tile_grid_size: grid of local regions CLAHE equalizes independently.

    Returns:
        BGR image of the same shape with normalized lighting.
    """
    if img is None:
        raise ValueError("img is None (failed to load?)")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected a BGR image (H, W, 3), got shape {img.shape}")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)

    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
