"""Run the detector over a whole video and write a watchable annotated copy.

Reads every frame (or every Nth with --skip), draws labeled boxes with the
trained model, and writes an .mp4 you can play in any video player.

    python src/annotate_video.py --video IMG_4670.MOV
    python src/annotate_video.py --video IMG_4670.MOV --skip 2 --conf 0.3

With --recommendations <dir>, each processed frame also gets a readable
overlay panel showing that frame's play recommendation (the frame_XXXXX.txt
reports written by src/recommend.py). Run both at the SAME --skip so frame
indices line up.

    python src/annotate_video.py --video IMG_6229.MOV --skip 5 \
        --recommendations outputs/recommendations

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


def _wrap(line: str, width: int = 52) -> list[str]:
    """Word-wrap a report line so it never overflows the panel."""
    if len(line) <= width:
        return [line]
    out, cur = [], ""
    for word in line.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            out.append(cur)
            cur = "    " + word  # indent continuations
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def draw_recommendation_panel(frame, report_text: str):
    """Blend a dark panel with the frame's recommendation onto the image.

    The RECOMMENDATION line is highlighted; long lines wrap. Panel sits at
    the top-left, sized to the text.
    """
    lines: list[str] = []
    for raw in report_text.rstrip().splitlines():
        lines.extend(_wrap(raw))

    scale, thick, lh, pad = 0.62, 2, 30, 14
    panel_w = min(frame.shape[1], 20 + int(max(len(l) for l in lines) * 12.5) + pad * 2)
    panel_h = len(lines) * lh + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.62, frame, 0.38, 0)

    y = pad + lh - 8
    for line in lines:
        if line.startswith("RECOMMENDATION"):
            color = (80, 255, 80)      # green highlight
        elif line.startswith('  -> this leaves ONE card'):
            color = (0, 215, 255)      # amber
        else:
            color = (255, 255, 255)
        cv2.putText(frame, line, (pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)
        y += lh
    return frame


def annotate_video(
    video: str,
    out_path: str | None = None,
    weights: str = "models/yolo.pt",
    classifier_weights: str = "models/classifier.pt",
    conf: float = 0.25,
    skip: int = 1,
    max_frames: int | None = None,
    recommendations: str | None = None,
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
                annotated = detector.visualize(frame, dets)
                if recommendations is not None:
                    rec_path = os.path.join(recommendations, f"frame_{written:05d}.txt")
                    if os.path.isfile(rec_path):
                        with open(rec_path) as f:
                            annotated = draw_recommendation_panel(annotated, f.read())
                writer.write(annotated)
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
    p.add_argument(
        "--recommendations",
        default=None,
        help="dir of frame_XXXXX.txt reports from src/recommend.py "
             "(use the same --skip both places so frames line up)",
    )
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
            recommendations=args.recommendations,
        )
    except FileNotFoundError as e:
        print(f"\n{e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
