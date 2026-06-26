"""Train the YOLOv8 region detector on the labeled TAKI dataset.

Run after you've labeled frames in Roboflow and exported them (YOLOv8 format)
into data/dataset/ so they match configs/data.yaml.

    python src/train.py --epochs 50

Produces models/yolo.pt (a copy of the run's best.pt) which the rest of the
pipeline loads.
"""
from __future__ import annotations

import argparse
import os
import shutil


def train(
    data: str = "configs/data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    base_model: str = "yolo26n.pt",
    out_weights: str = "models/yolo.pt",
) -> str:
    """Fine-tune a YOLO model and copy the best weights to `out_weights`.

    Args:
        data:        path to the dataset YAML (class names + train/val paths).
        epochs:      training epochs.
        imgsz:       training image size.
        base_model:  pretrained checkpoint to start from (YOLO26 nano by
                     default — latest gen, better small-object detection,
                     plenty for the 2 region classes).
        out_weights: where to copy the resulting best.pt.

    Returns:
        path to the copied weights (out_weights).
    """
    if not os.path.isfile(data):
        raise FileNotFoundError(
            f"dataset config not found: {data!r}. Export your Roboflow labels "
            f"into data/dataset/ first (see README)."
        )
    from ultralytics import YOLO

    # Absolute path so Ultralytics doesn't prepend its own runs_dir and nest
    # the output under runs/detect/outputs/runs/detect.
    project = os.path.abspath("outputs/runs")

    model = YOLO(base_model)  # downloads the pretrained checkpoint on first use
    results = model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        project=project,   # keep all training artifacts under outputs/
        name="detect",
        exist_ok=True,
    )

    best = os.path.join(results.save_dir, "weights", "best.pt")
    if not os.path.isfile(best):
        raise FileNotFoundError(f"training finished but {best!r} is missing")
    os.makedirs(os.path.dirname(out_weights), exist_ok=True)
    shutil.copy(best, out_weights)
    print(f"\nTrained weights copied to {out_weights}")
    return out_weights


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the YOLOv8 TAKI region detector.")
    p.add_argument("--data", default="configs/data.yaml", help="dataset YAML")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--model", default="yolo26n.pt", help="pretrained base checkpoint")
    p.add_argument("--out", default="models/yolo.pt", help="output weights path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        base_model=args.model,
        out_weights=args.out,
    )


if __name__ == "__main__":
    main()
