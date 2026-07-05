"""Train the card-type classifier on the auto-labeled crops.

Run after scripts/build_classifier_dataset.py has produced
data/classifier/{train,val}/<class>/*.jpg.

    python src/train_classifier.py --epochs 40

Produces models/classifier.pt, which the pipeline will use to turn each
detected card crop into a card type (1..9, plus, plus_2, stop, ...).
"""
from __future__ import annotations

import argparse
import os
import shutil


def train(
    data: str = "data/classifier",
    epochs: int = 40,
    imgsz: int = 224,
    base_model: str = "yolo26n-cls.pt",
    out_weights: str = "models/classifier.pt",
    patience: int = 15,
) -> str:
    """Fine-tune a YOLO classification model; copy best weights to out_weights."""
    if not os.path.isdir(os.path.join(data, "train")):
        raise FileNotFoundError(
            f"no classifier dataset at {data!r}. Build it first:\n"
            f"  python scripts/build_classifier_dataset.py --src <photo dump>"
        )
    from ultralytics import YOLO

    project = os.path.abspath("outputs/runs")  # keep artifacts under outputs/

    model = YOLO(base_model)
    results = model.train(
        data=os.path.abspath(data),
        epochs=epochs,
        imgsz=imgsz,
        project=project,
        name="classify",
        exist_ok=True,
        patience=patience,
    )

    best = os.path.join(results.save_dir, "weights", "best.pt")
    if not os.path.isfile(best):
        raise FileNotFoundError(f"training finished but {best!r} is missing")
    os.makedirs(os.path.dirname(out_weights), exist_ok=True)
    shutil.copy(best, out_weights)
    print(f"\nTrained classifier copied to {out_weights}")
    return out_weights


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the TAKI card-type classifier.")
    p.add_argument("--data", default="data/classifier", help="dataset root")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--model", default="yolo26n-cls.pt", help="pretrained base checkpoint")
    p.add_argument("--out", default="models/classifier.pt", help="output weights path")
    p.add_argument("--patience", type=int, default=15, help="early-stopping patience")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        base_model=args.model,
        out_weights=args.out,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
