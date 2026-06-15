"""TAKI Vision — Phase 1 orchestrator.

video -> frame extraction -> (optional preprocess) -> YOLOv8 region detection
      -> annotated frames + per-frame JSON, all written under outputs/.

    python main.py --video IMG_4670.MOV --skip 10
    python main.py --video IMG_4670.MOV --skip 10 --preprocess

Requires a trained model at models/yolo.pt (see README, "How to run YOLO").
"""
from __future__ import annotations

import argparse
import json
import os

import cv2

from src.detection import Detector
from src.preprocess import normalize_lighting
from src.video_to_frames import extract_frames


def run(
    video: str,
    skip: int = 10,
    max_frames: int | None = None,
    weights: str = "models/yolo.pt",
    out_dir: str = "outputs/detections",
    preprocess: bool = False,
) -> str:
    """Extract frames, detect regions, and write annotated frames + JSON.

    Returns the output directory.
    """
    detector = Detector(model_path=weights)  # raises with a clear hint if untrained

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
        if preprocess:
            frame = normalize_lighting(frame)

        dets = detector.detect(frame)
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
    p.add_argument("--out", default="outputs/detections", help="output directory")
    p.add_argument(
        "--preprocess",
        action="store_true",
        help="apply CLAHE lighting normalization before detection",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        run(
            video=args.video,
            skip=args.skip,
            max_frames=args.max_frames,
            weights=args.weights,
            out_dir=args.out,
            preprocess=args.preprocess,
        )
    except FileNotFoundError as e:
        # Most likely the model isn't trained yet — show the hint, don't traceback.
        print(f"\n{e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
