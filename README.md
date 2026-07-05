# TAKI Vision

Understand a game of **TAKI** (Israeli color-card game) from a video. The system
watches a `.MOV` of cards on a table and reconstructs the game state.

Full target pipeline:

```
VIDEO → Frame Extraction → YOLOv8 Region Detection → Crop Cards
      → Card Classification → Assign Cards to Players → Game-State Logic → JSON
```

**Phase 1 (this code)** covers the first stages only:
frame extraction (with frame skip) → preprocessing → **YOLOv8 detection of regions**
(`card`, `hand_cluster`, `discard_pile`, `draw_pile`).

## Project layout

```
src/        the real pipeline (frame extraction, preprocess, detection, training)
configs/    data.yaml — YOLO class names + dataset paths
models/      trained weights (yolo.pt) — gitignored, you train these
data/        frames_to_label/ and dataset/ — gitignored, lives in Roboflow
experiments/ old classical-CV scratch scripts (not part of the pipeline)
outputs/     ALL run artifacts (annotated frames, JSON) — gitignored
main.py      orchestrator: video → frames → preprocess → detect → outputs/
IMG_4670.MOV sample input video (tracked so it ships with the repo)
```

## Setup

```bash
python3 -m venv venv          # already created
source venv/bin/activate
pip install -r requirements.txt
```

## How to run YOLO (the full loop)

YOLOv8 cannot detect TAKI regions out of the box — it must be **trained on labeled
frames**. The loop is: sample diverse frames → label them → train → run detection.

1. **Sample frames to label** (evenly spaced across the clip for varied lighting):
   ```bash
   python src/video_to_frames.py --video IMG_4670.MOV --sample 80 --out data/frames_to_label
   ```
2. **Label** `data/frames_to_label/` in a free [Roboflow](https://roboflow.com) project.
   Draw boxes for the 2 classes: `card` (face-up), `upside` (face-down).
   Export in **YOLO** format, then build the split with
   `python scripts/build_dataset.py`.
3. **Train the detector** (produces `models/yolo.pt`):
   ```bash
   python src/train.py --epochs 150 --patience 25
   ```
4. **Train the card-type classifier** — no hand labeling needed. Photograph
   cards in batches of one type (folder per type), then let the detector
   auto-crop and auto-label them (see `docs/auto_labeling_classifier.md`):
   ```bash
   python scripts/build_classifier_dataset.py --src <photo-dump>   # -> data/classifier/
   python src/train_classifier.py                                  # -> models/classifier.pt
   ```
5. **Run the pipeline** on a video (detect → crop → classify):
   ```bash
   python main.py --video IMG_4670.MOV --skip 10          # frames + JSON -> outputs/detections/
   python src/annotate_video.py --video IMG_4670.MOV      # watchable annotated .mp4 -> outputs/
   ```
   Each detected card is cropped and classified into its type
   (`1`, `3`–`9`, `plus`, `plus_2`, `stop`, `change_color`, `change_direction`,
   `open_taki`, `super_taki`); boxes in the output show the type and its
   confidence. Without `models/classifier.pt` the pipeline degrades gracefully
   to detection-only.

Until `models/yolo.pt` exists, `main.py` exits with a "train one first" hint
rather than crashing.
