"""Extract frames from a TAKI game video.

Two modes:
  * extract_frames(...)  -- walk the video keeping every Nth frame (frame skip).
                            Use this to build the per-frame stream the detector runs on.
  * sample_frames(...)   -- grab N evenly-spaced frames across the whole clip.
                            Use this to pick a diverse set to label in Roboflow
                            (varied lighting / game states).

CLI examples:
    python src/video_to_frames.py --video IMG_4670.MOV --skip 10 --out outputs/frames
    python src/video_to_frames.py --video IMG_4670.MOV --sample 80 --out data/frames_to_label
"""
from __future__ import annotations

import argparse
import os

import cv2


def _save(frame, path: str) -> None:
    """Write a frame, raising if OpenCV silently fails (e.g. missing dir / bad codec).

    cv2.imwrite returns False instead of throwing, which previously let the old
    code print "Saved" for files that were never written. We check it here.
    """
    if not cv2.imwrite(path, frame):
        raise IOError(f"cv2.imwrite failed for {path!r} (check directory and extension)")


def extract_frames(
    video_path: str,
    out_dir: str,
    skip: int = 10,
    max_frames: int | None = None,
    prefix: str = "frame",
) -> list[str]:
    """Keep every `skip`-th frame of the video and save it as a JPG.

    Args:
        video_path: path to the source .MOV/.mp4.
        out_dir:    directory to write JPGs into (created if missing).
        skip:       keep one frame every `skip` frames (skip=1 keeps all).
        max_frames: stop after saving this many frames (None = no limit).
        prefix:     output filename prefix -> {prefix}_{index:05d}.jpg.

    Returns:
        list of written file paths.
    """
    if skip < 1:
        raise ValueError(f"skip must be >= 1, got {skip}")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"could not open video: {video_path!r}")

    saved: list[str] = []
    frame_pos = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break  # end of video
            if frame_pos % skip == 0:
                path = os.path.join(out_dir, f"{prefix}_{len(saved):05d}.jpg")
                _save(frame, path)
                saved.append(path)
                if max_frames is not None and len(saved) >= max_frames:
                    break
            frame_pos += 1
    finally:
        cap.release()

    return saved


def sample_frames(
    video_path: str,
    out_dir: str,
    n: int,
    prefix: str = "sample",
) -> list[str]:
    """Grab `n` evenly-spaced frames across the whole video.

    Seeking by frame index gives good coverage of varied lighting / game states,
    which is what you want for an annotation set.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"could not open video: {video_path!r}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise IOError(f"video reports no frames (corrupt?): {video_path!r}")

    n = min(n, total)
    # evenly spaced indices across [0, total)
    indices = [round(i * (total - 1) / max(n - 1, 1)) for i in range(n)]

    saved: list[str] = []
    try:
        for out_i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame = cap.read()
            if not success:
                continue  # skip unreadable index rather than abort the whole run
            path = os.path.join(out_dir, f"{prefix}_{out_i:05d}.jpg")
            _save(frame, path)
            saved.append(path)
    finally:
        cap.release()

    return saved


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract frames from a TAKI game video.")
    p.add_argument("--video", required=True, help="path to source video (.MOV/.mp4)")
    p.add_argument("--out", required=True, help="output directory for frames")
    p.add_argument(
        "--skip",
        type=int,
        default=10,
        help="keep one frame every N frames (default: 10). Ignored if --sample is set.",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="stop after this many frames (extract mode only)",
    )
    p.add_argument(
        "--sample",
        type=int,
        default=None,
        help="instead of skipping, grab this many evenly-spaced frames (for labeling)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.sample is not None:
        paths = sample_frames(args.video, args.out, args.sample)
        print(f"Sampled {len(paths)} frames -> {args.out}")
    else:
        paths = extract_frames(
            args.video, args.out, skip=args.skip, max_frames=args.max_frames
        )
        print(f"Extracted {len(paths)} frames (skip={args.skip}) -> {args.out}")


if __name__ == "__main__":
    main()
