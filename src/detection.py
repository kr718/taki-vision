"""YOLOv8 region detector for TAKI frames.

Wraps a trained ultralytics YOLO model and exposes a small, file-I/O-free API:
detect -> boxes, visualize -> annotated image, crop -> region images. Callers
(e.g. main.py) decide where to save things, so this module never writes to disk.

The model must be trained first (see src/train.py / README); without
models/yolo.pt there is nothing to load.
"""
from __future__ import annotations

import os

import cv2

# Per-class box colors (BGR) for visualization. Falls back to white for any
# class not listed. The authoritative id->name map comes from the trained
# model itself (self.model.names), so this only needs colors.
_COLORS = {
    "card": (0, 255, 0),      # green — face-up card
    "upside": (0, 0, 255),    # red — face-down / upside card
}
_DEFAULT_COLOR = (255, 255, 255)


class Detector:
    """Thin wrapper around a trained YOLOv8 model."""

    def __init__(self, model_path: str = "models/yolo.pt", conf: float = 0.25):
        """Load the trained weights.

        Args:
            model_path: path to the trained .pt file.
            conf:       confidence threshold for detections.

        Raises:
            FileNotFoundError: with a pointer to the README if weights are missing.
        """
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"No model at {model_path!r}. Train one first:\n"
                f"  python src/train.py --epochs 50\n"
                f"(see README, 'How to run YOLO')."
            )
        # Imported lazily so the rest of the pipeline (and --help) work without
        # the heavy ultralytics/torch import.
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, frame) -> list[dict]:
        """Run detection on a single BGR frame.

        Returns:
            list of {"cls": str, "cls_id": int, "conf": float,
                     "xyxy": [x1, y1, x2, y2]} (pixel coords, ints).
        """
        results = self.model.predict(frame, conf=self.conf, verbose=False)
        dets: list[dict] = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                dets.append(
                    {
                        "cls_id": cls_id,
                        "cls": self._name(cls_id),
                        "conf": round(float(box.conf[0]), 4),
                        "xyxy": [x1, y1, x2, y2],
                    }
                )
        return dets

    def visualize(self, frame, dets: list[dict]):
        """Return a copy of `frame` with labeled boxes drawn."""
        out = frame.copy()
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            color = _COLORS.get(d["cls"], _DEFAULT_COLOR)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            # If the classification stage attached a card type, show that
            # instead of the generic detector class; prefix the card color
            # when the color stage ran (e.g. "red stop 0.99").
            if "type" in d:
                color_prefix = f"{d['color']} " if d.get("color") not in (None, "multi") else ""
                if d.get("color") == "multi":
                    color_prefix = ""  # super_taki/change_color names imply multi
                label = f"{color_prefix}{d['type']} {d['type_conf']:.2f}"
            else:
                label = f"{d['cls']} {d['conf']:.2f}"
            cv2.putText(
                out, label, (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
            )
        return out

    def crop(self, frame, dets: list[dict]) -> list[dict]:
        """Crop each detected region. Sets up the later "Crop Cards" stage.

        Returns:
            list of {"cls": str, "conf": float, "xyxy": [...], "image": ndarray}.
        """
        h, w = frame.shape[:2]
        crops: list[dict] = []
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            # clamp to frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crops.append({**d, "image": frame[y1:y2, x1:x2].copy()})
        return crops

    def _name(self, cls_id: int) -> str:
        # The trained model carries its own id->name map (from data.yaml at
        # train time) — use it as the source of truth so names never drift.
        return self.model.names.get(cls_id, str(cls_id))
