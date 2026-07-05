"""Card color extraction — the third perception layer.

A TAKI card is a white card with a saturated colored glyph, and the four card
colors (red / yellow / green / blue) sit far apart on the hue wheel. So color
does not need a learned model: mask the saturated+bright pixels (that removes
the white card face, shadows, and table), histogram their hue into the four
color buckets, and take the dominant one.

Multi-color cards (super_taki, change_color) are wildcards by rule — the type
from the classifier already identifies them, so they're labeled "multi"
without any pixel analysis.

Hue buckets calibrated empirically on real game frames (OpenCV hue is 0-180):
  red    ~0 and ~175 (wraps around zero)
  yellow ~15-30 (this deck's yellow leans orange)
  green  ~40-85
  blue   ~100-120
The 135-160 band (purple glyph shading) is deliberately unbucketed so 3D
drop-shadows don't pollute the vote.
"""
from __future__ import annotations

import cv2
import numpy as np

# Card types whose face is multi-colored; color analysis is meaningless there.
MULTI_COLOR_TYPES = {"super_taki", "change_color"}

# hue -> bucket boundaries (OpenCV hue range 0..180)
_BUCKETS = {
    "yellow": (8, 38),
    "green": (38, 88),
    "blue": (88, 135),
    # red is the wraparound: h < 8 or h >= 160, handled separately
}

# saturation / value floor for "this pixel belongs to the glyph"
_SAT_MIN = 70
_VAL_MIN = 70
# shrink the detection box by this fraction per side before analysis, so the
# brown table (hue ~15, dangerously close to yellow) never enters the vote
_SHRINK = 0.12
# dominant bucket must own at least this fraction of glyph pixels
_MIN_DOMINANCE = 0.40
# and the glyph must cover at least this fraction of the crop
_MIN_GLYPH_FRAC = 0.02


def dominant_color(frame, xyxy) -> dict:
    """Return {"color": str, "color_conf": float} for one card box.

    color is one of red/yellow/green/blue, or "unknown" when no hue
    dominates (occluded sliver, motion blur, off-palette content).
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    dx, dy = int((x2 - x1) * _SHRINK), int((y2 - y1) * _SHRINK)
    x1, y1 = max(0, x1 + dx), max(0, y1 + dy)
    x2, y2 = min(w_img, x2 - dx), min(h_img, y2 - dy)
    if x2 <= x1 or y2 <= y1:
        return {"color": "unknown", "color_conf": 0.0}

    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glyph = (sat > _SAT_MIN) & (val > _VAL_MIN)
    if glyph.mean() < _MIN_GLYPH_FRAC:
        return {"color": "unknown", "color_conf": 0.0}

    hues = hue[glyph]
    total = len(hues)
    votes = {"red": int(np.count_nonzero((hues < 8) | (hues >= 160)))}
    for name, (lo, hi) in _BUCKETS.items():
        votes[name] = int(np.count_nonzero((hues >= lo) & (hues < hi)))

    color = max(votes, key=votes.get)
    conf = votes[color] / total
    if conf < _MIN_DOMINANCE:
        return {"color": "unknown", "color_conf": round(conf, 4)}
    return {"color": color, "color_conf": round(conf, 4)}


def color_detections(frame, dets: list[dict]) -> list[dict]:
    """Attach "color"/"color_conf" to classified card detections.

    Multi-color types get color="multi" by rule; single-color types get the
    dominant-hue vote; detections without a type (or non-cards) pass through.
    """
    out = []
    for d in dets:
        if d["cls"] == "card" and "type" in d:
            if d["type"] in MULTI_COLOR_TYPES:
                d = {**d, "color": "multi", "color_conf": 1.0}
            else:
                d = {**d, **dominant_color(frame, d["xyxy"])}
        out.append(d)
    return out
