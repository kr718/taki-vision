"""Lighting normalization for TAKI frames.

The video is shot on a brown wooden table under varied lighting, which washes out
the white cards inconsistently. CLAHE (Contrast Limited Adaptive Histogram
Equalization) on the L channel of LAB evens out local brightness without blowing
out colors — this is the cleanest of the classical-CV experiments (see
experiments/lab.py).

This is an OPTIONAL toggle. YOLOv8 trains directly on RGB and does its own
augmentation, so detection often works fine on raw frames. If you DO enable it,
apply it identically at train time and inference time, otherwise the model sees a
different distribution than it was trained on.

Usage:
    from src.preprocess import normalize_lighting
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
