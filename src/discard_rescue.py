"""Rescue missed discard-spot detections with a zoomed low-confidence pass.

The global detector pass sometimes misses the single card on the discard
spot (small relative size, table-seam background, glare, dealing hands).
Because the discard position is ANCHORED at setup, we can afford a second
chance: for every frame with no card on the spot, crop a window around the
anchor, run the detector on the zoom at a low confidence threshold, and
keep only boxes whose center lands inside the pile radius. Rescued cards
are classified + colored like any other and merged back into the
detections JSON (flagged "rescued": true).

    python src/discard_rescue.py --detections outputs/detections_6248/detections.json \
        --video IMG_6248_1080p.mp4 --skip 15 --players 4

Then re-run src/game_engine.py on the updated JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_color import dominant_color
from src.classification import CardClassifier, crop_with_margin
from src.detection import Detector
from src.game_engine import GameEngine
from src.game_state import _center


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Zoomed low-conf rescue of discard-spot cards.")
    p.add_argument("--detections", required=True, help="detections JSON from main.py")
    p.add_argument("--video", required=True, help="the video the detections came from")
    p.add_argument("--skip", type=int, required=True,
                   help="the --skip the detections were produced with")
    p.add_argument("--players", type=int, default=None, help="known player count")
    p.add_argument("--conf", type=float, default=0.08,
                   help="low confidence threshold for the rescue pass")
    p.add_argument("--rescue-hands", type=int, default=0, metavar="N",
                   help="also rescue missed cards inside hand bands over the "
                        "first N frames (registration window)")
    p.add_argument("--out", default=None, help="output JSON (default: overwrite input)")
    args = p.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    # the engine's SETUP gives us the anchored discard spot
    engine = GameEngine(frames, expected_players=args.players)
    anchor, radius = engine.discard_anchor, engine._pile_radius
    print(f"discard anchor {tuple(round(v) for v in anchor)}, pile radius {radius:.0f}px")

    missing = [i for i, fr in enumerate(frames)
               if not any(d["cls"] == "card" and math.dist(_center(d), anchor) <= radius
                          for d in fr["detections"])]
    print(f"frames missing a discard-spot card: {len(missing)}/{len(frames)}")
    if not missing:
        print("nothing to rescue")
        return

    detector = Detector(conf=args.conf)
    classifier = CardClassifier()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video {args.video!r}")

    # zoom window around the anchor, clamped to the frame
    win = int(radius * 3.0)
    rescued = 0
    for i in missing:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * args.skip)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        x0 = max(0, int(anchor[0]) - win)
        y0 = max(0, int(anchor[1]) - win)
        x1 = min(w, int(anchor[0]) + win)
        y1 = min(h, int(anchor[1]) + win)
        crop = img[y0:y1, x0:x1]

        best = None
        for d in detector.detect(crop):
            if d["cls"] != "card":
                continue
            gx1, gy1, gx2, gy2 = (d["xyxy"][0] + x0, d["xyxy"][1] + y0,
                                  d["xyxy"][2] + x0, d["xyxy"][3] + y0)
            g = {**d, "xyxy": [gx1, gy1, gx2, gy2]}
            if math.dist(_center(g), anchor) > radius:
                continue  # low-conf noise outside the pile spot
            if best is None or g["conf"] > best["conf"]:
                best = g
        if best is None:
            continue

        card_img = crop_with_margin(img, best["xyxy"])
        if card_img is not None:
            cls = classifier.classify([card_img])[0]
            best.update(cls)
            best.update(dominant_color(img, best["xyxy"]))
        best["rescued"] = True
        frames[i]["detections"].append(best)
        rescued += 1

    # ---- optional: rescue missed cards inside the hand bands during the
    #      registration window (zoomed low-conf pass per under-8 band)
    hand_rescued = 0
    if args.rescue_hands > 0:
        from src.game_engine import STARTING_HAND, _iou, dedup_cards

        for i in range(min(args.rescue_hands, len(frames))):
            fr = frames[i]
            observed, _ = engine._assign(fr["detections"])
            for player, cards in observed.items():
                if len(cards) >= STARTING_HAND:
                    continue
                b = engine.bands[player]
                if b.axis == "h":
                    x0, y0, x1, y1 = b.along_lo, b.cross_lo, b.along_hi, b.cross_hi
                else:
                    x0, y0, x1, y1 = b.cross_lo, b.along_lo, b.cross_hi, b.along_hi
                cap.set(cv2.CAP_PROP_POS_FRAMES, i * args.skip)
                ok, img = cap.read()
                if not ok:
                    continue
                h, w = img.shape[:2]
                m = int(engine._pile_radius * 0.5)
                cx0, cy0 = max(0, int(x0) - m), max(0, int(y0) - m)
                cx1, cy1 = min(w, int(x1) + m), min(h, int(y1) + m)
                crop = img[cy0:cy1, cx0:cx1]
                if crop.size == 0:
                    continue
                existing = [d for d in fr["detections"] if d["cls"] == "card"]
                for d in detector.detect(crop):
                    if d["cls"] != "card":
                        continue
                    g = {**d, "xyxy": [d["xyxy"][0] + cx0, d["xyxy"][1] + cy0,
                                       d["xyxy"][2] + cx0, d["xyxy"][3] + cy0]}
                    if not b.contains(_center(g)):
                        continue
                    if any(_iou(g, e) > 0.40 for e in existing):
                        continue  # already detected by the normal pass
                    card_img = crop_with_margin(img, g["xyxy"])
                    if card_img is None:
                        continue
                    g.update(classifier.classify([card_img])[0])
                    g.update(dominant_color(img, g["xyxy"]))
                    g["rescued"] = True
                    fr["detections"].append(g)
                    existing.append(g)
                    hand_rescued += 1

    cap.release()
    out = args.out or args.detections
    with open(out, "w") as f:
        json.dump(frames, f, indent=2)
    print(f"rescued {rescued}/{len(missing)} missing discard cards -> {out}")
    if args.rescue_hands:
        print(f"rescued {hand_rescued} missed hand cards in the first "
              f"{args.rescue_hands} frames")


if __name__ == "__main__":
    main()
