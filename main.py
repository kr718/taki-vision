"""TAKI Vision — pipeline orchestrator.

video -> frame extraction -> YOLO region detection -> crop cards
      -> card-type classification -> annotated frames + per-frame JSON,
all written under outputs/.

    python main.py --video IMG_4670.MOV --skip 10

Detection runs on raw RGB frames (YOLO does its own normalization and
photometric augmentation). See experiments/preprocess.py for the CLAHE
lighting-normalization experiment we chose not to use.

Requires a trained detector at models/yolo.pt; if models/classifier.pt
exists, each detected card is also cropped and classified into its card
type (1, 3-9, plus, stop, ...). Without it, detection-only.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2

from src.card_color import color_detections
from src.classification import CardClassifier, classify_detections
from src.detection import Detector
from src.video_to_frames import extract_frames


def run(
    video: str,
    skip: int = 10,
    max_frames: int | None = None,
    weights: str = "models/yolo.pt",
    classifier_weights: str = "models/classifier.pt",
    out_dir: str = "outputs/detections",
) -> str:
    """Extract frames, detect regions, classify cards, write frames + JSON.

    Returns the output directory.
    """
    detector = Detector(model_path=weights)  # raises with a clear hint if untrained
    try:
        classifier = CardClassifier(model_path=classifier_weights)
    except FileNotFoundError as e:
        print(f"WARN: {e}\nContinuing detection-only (no card types).")
        classifier = None

    frames_dir = os.path.join(out_dir, "frames")
    annotated_dir = os.path.join(out_dir, "annotated")
    os.makedirs(annotated_dir, exist_ok=True)

    frame_paths = extract_frames(video, frames_dir, skip=skip, max_frames=max_frames)
    print(f"Extracted {len(frame_paths)} frames -> {frames_dir}")

    summary: list[dict] = []
    for path in frame_paths:
        frame = cv2.imread(path)
        if frame is None:
            print(f"  WARN: could not read {path}, skipping")
            continue

        dets = detector.detect(frame)
        if classifier is not None:
            dets = classify_detections(frame, dets, classifier)
            dets = color_detections(frame, dets)
        name = os.path.splitext(os.path.basename(path))[0]

        annotated = detector.visualize(frame, dets)
        cv2.imwrite(os.path.join(annotated_dir, f"{name}.jpg"), annotated)
        summary.append({"frame": name, "detections": dets})

    json_path = os.path.join(out_dir, "detections.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    total = sum(len(s["detections"]) for s in summary)
    print(f"Detected {total} regions across {len(summary)} frames")
    print(f"Annotated frames -> {annotated_dir}")
    print(f"Detection JSON   -> {json_path}")
    return out_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TAKI Vision Phase 1 pipeline.")
    p.add_argument("--video", default="IMG_4670.MOV", help="source video path")
    p.add_argument("--skip", type=int, default=10, help="keep one frame every N")
    p.add_argument("--max-frames", type=int, default=None, help="cap frames processed")
    p.add_argument("--weights", default="models/yolo.pt", help="trained YOLO weights")
    p.add_argument(
        "--classifier",
        default="models/classifier.pt",
        help="trained card-type classifier weights",
    )
    p.add_argument("--out", default="outputs/detections", help="output directory")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        run(
            video=args.video,
            skip=args.skip,
            max_frames=args.max_frames,
            weights=args.weights,
            classifier_weights=args.classifier,
            out_dir=args.out,
        )
    except FileNotFoundError as e:
        # Most likely the model isn't trained yet — show the hint, don't traceback.
        print(f"\n{e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
