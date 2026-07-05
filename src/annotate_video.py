"""Run the detector over a whole video and write a watchable annotated copy.

Reads every frame (or every Nth with --skip), draws labeled boxes with the
trained model, and writes an .mp4 you can play in any video player.

    python src/annotate_video.py --video IMG_4670.MOV
    python src/annotate_video.py --video IMG_4670.MOV --skip 2 --conf 0.3

Output: outputs/<video-stem>_annotated.mp4
Requires a trained model at models/yolo.pt (see README).
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

# Allow running as a plain script (python src/annotate_video.py) by ensuring the
# repo root is importable, not just the src/ dir.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_color import color_detections
from src.classification import CardClassifier, classify_detections
from src.detection import Detector


def annotate_video(
    video: str,
    out_path: str | None = None,
    weights: str = "models/yolo.pt",
    classifier_weights: str = "models/classifier.pt",
    conf: float = 0.25,
    skip: int = 1,
    max_frames: int | None = None,
) -> str:
    """Write an annotated copy of `video`. Returns the output path."""
    if not os.path.isfile(video):
        raise FileNotFoundError(video)
    detector = Detector(model_path=weights, conf=conf)  # clear hint if untrained
    try:
        classifier = CardClassifier(model_path=classifier_weights)
    except FileNotFoundError as e:
        print(f"WARN: {e}\nContinuing detection-only (no card types).")
        classifier = None

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"could not open video: {video!r}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # if we skip frames, lower the output fps so playback keeps real-time speed
    out_fps = fps / max(skip, 1)

    if out_path is None:
        stem = os.path.splitext(os.path.basename(video))[0]
        out_path = os.path.join("outputs", f"{stem}_annotated.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"could not open VideoWriter for {out_path!r}")

    frame_pos = written = total_dets = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_pos % skip == 0:
                dets = detector.detect(frame)
                if classifier is not None:
                    dets = classify_detections(frame, dets, classifier)
                    dets = color_detections(frame, dets)
                total_dets += len(dets)
                writer.write(detector.visualize(frame, dets))
                written += 1
                if written % 60 == 0:
                    print(f"  ...{written} frames annotated")
                if max_frames is not None and written >= max_frames:
                    break
            frame_pos += 1
    finally:
        writer.release()
        cap.release()

    print(f"Annotated {written} frames ({total_dets} total boxes)")
    print(f"Output video -> {out_path}")
    return out_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write an annotated copy of a video.")
    p.add_argument("--video", default="IMG_4670.MOV", help="source video")
    p.add_argument("--out", default=None, help="output .mp4 (default outputs/<stem>_annotated.mp4)")
    p.add_argument("--weights", default="models/yolo.pt", help="trained YOLO weights")
    p.add_argument(
        "--classifier",
        default="models/classifier.pt",
        help="trained card-type classifier weights",
    )
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--skip", type=int, default=1, help="annotate every Nth frame")
    p.add_argument("--max-frames", type=int, default=None, help="cap frames written")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        annotate_video(
            video=args.video,
            out_path=args.out,
            weights=args.weights,
            classifier_weights=args.classifier,
            conf=args.conf,
            skip=args.skip,
            max_frames=args.max_frames,
        )
    except FileNotFoundError as e:
        print(f"\n{e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
