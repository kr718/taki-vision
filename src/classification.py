"""Card-type classification for detected card crops.

Second stage of the perception pipeline: the detector finds card boxes,
each box is cropped, and this classifier decides WHICH card it is
(1, 3-9, plus, plus_2, stop, change_color, change_direction, open_taki,
super_taki).

Trained by src/train_classifier.py on the auto-labeled crops in
data/classifier/ (see docs/auto_labeling_classifier.md).

Usage:
    clf = CardClassifier()                      # loads models/classifier.pt
    results = clf.classify(crops)               # list of BGR crop images
    # -> [{"type": "stop", "type_conf": 0.99}, ...]
"""
from __future__ import annotations

import os

# Crop margin around detector boxes; matches scripts/build_classifier_dataset.py
# so inference crops look like the crops the classifier was trained on.
CROP_MARGIN = 0.05


class CardClassifier:
    """Thin wrapper around the trained yolo26n-cls card-type model."""

    def __init__(self, model_path: str = "models/classifier.pt"):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"No classifier at {model_path!r}. Train one first:\n"
                f"  python scripts/build_classifier_dataset.py --src <photo dump>\n"
                f"  python src/train_classifier.py"
            )
        from ultralytics import YOLO  # lazy: keep --help fast

        self.model = YOLO(model_path)
        self.names = self.model.names

    def classify(self, crops: list) -> list[dict]:
        """Classify a batch of BGR crop images.

        Returns one {"type": str, "type_conf": float} per crop, in order.
        """
        if not crops:
            return []
        results = self.model.predict(crops, verbose=False, imgsz=224)
        return [
            {
                "type": self.names[int(r.probs.top1)],
                "type_conf": round(float(r.probs.top1conf), 4),
            }
            for r in results
        ]


def crop_with_margin(frame, xyxy, margin: float = CROP_MARGIN):
    """Crop a detection box with the same margin used at classifier training."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def classify_detections(frame, dets: list[dict], classifier: CardClassifier) -> list[dict]:
    """Enrich `card` detections with their card type.

    Crops every det with cls == "card" out of `frame`, batch-classifies the
    crops, and returns the detections with "type"/"type_conf" added. Non-card
    detections (e.g. "upside") pass through unchanged.
    """
    card_idx = [i for i, d in enumerate(dets) if d["cls"] == "card"]
    crops, keep = [], []
    for i in card_idx:
        crop = crop_with_margin(frame, dets[i]["xyxy"])
        if crop is not None:
            crops.append(crop)
            keep.append(i)
    for i, result in zip(keep, classifier.classify(crops)):
        dets[i] = {**dets[i], **result}
    return dets
