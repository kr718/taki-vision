# Bootstrapped Auto-Labeling: Using a Trained Detector to Build a Card-Type Classifier Without Manual Annotation

## Background and Motivation

The TAKI-vision project reconstructs the state of a TAKI card game from video. Its
perception pipeline is deliberately split into two stages: a **detector** that answers
*"where are the cards?"* and a **classifier** that answers *"which card is this?"*. The
first stage was solved earlier in the project: a YOLO26-nano detector, fine-tuned on 142
hand-labeled frames, localizes face-up cards and the face-down pile with mAP50 ≈ 0.99 on a
held-out validation set.

The second stage posed a data problem. A classifier for the 15 TAKI card types
(the digits 1 and 3–9, plus, plus_2, stop, change_color, change_direction, open_taki, and
super_taki) needs thousands of labeled example images to train reliably. Producing such a
dataset by hand — drawing a bounding box around every card and typing its type — is
exactly the kind of slow, error-prone manual annotation the earlier phase required, and it
scales linearly with dataset size. The central idea of this phase was to **eliminate that
manual labeling entirely by letting the already-trained detector do it for us**.

## The Core Idea: Labels From Folder Structure, Boxes From the Detector

A classifier, unlike a detector, does not need bounding-box annotations. It trains on
cropped images of single objects, sorted into one folder per class. This observation
suggests a shortcut: if we can obtain *cropped single-card images that are already sorted
by type*, no annotation tool is ever needed.

We arranged the data collection so that the *label is encoded in the filesystem rather
than in an annotation file*. Cards were photographed in batches of a single type — for
example, a table covered only with "stop" cards — and each batch was saved into a folder
named after that type. Every photograph in `stop/` therefore contains only stop cards.
This turns labeling into an act of sorting photos into folders, which happens naturally at
capture time and costs nothing.

The bounding boxes then come from the Phase-1 detector. For each photo, the detector
finds every card; each detected box is cropped out (with a 5% margin so the card edge
survives) and saved as one training image whose class is simply the name of the folder the
photo came from. The pipeline is:

```
photo in <type>/  →  YOLO26 detector  →  N card boxes  →  N crops labeled <type>
```

This is a form of **weak supervision** or **model bootstrapping**: the output of one
trained model becomes the training data of the next. It also has a multiplying effect —
each photograph contained 5–9 cards, so 778 photos yielded **5,287 labeled crops**, an
effective ~7× amplification of the capture effort with zero minutes of manual box-drawing.

## Methodological Safeguards

Three design decisions were required to make the resulting dataset trustworthy.

**1. Train/validation split by source photo, not by crop.** Crops taken from the same
photograph are near-duplicates: identical lighting, background, and card copies. If crops
were shuffled individually, two crops of the same physical card could land on both sides
of the split, and validation accuracy would be inflated by memorization rather than
measuring generalization. The split (80/20) is therefore performed at the *photo* level,
and all crops inherit their photo's side of the split.

**2. A confidence floor tuned against distribution shift.** Crops were only taken from
detections above a confidence threshold, so mislocalized boxes would not inject garbage
into the training set. Interestingly, this surfaced a real distribution-shift effect: the
super_taki batch had been photographed on a woven fabric surface, while the detector was
trained on cards lying on a wooden table. The detector still localized these cards
correctly but with visibly lower confidence (~0.43 instead of >0.9), and at the initial
0.5 threshold nearly the whole class was lost. Because every photo in the dump contains
only cards — there is nothing else a false positive could latch onto — the threshold could
be safely lowered to 0.3, recovering the class. This is a small but instructive example of
out-of-distribution behavior in deployed models, worth noting in its own right.

**3. Hygiene of the raw dump.** The photo transfer produced macOS `._*` AppleDouble
metadata files alongside every image; these were filtered out before processing, and one
photograph in which no card could be detected at any usable confidence was excluded and
logged rather than silently dropped.

## Training and Results

A YOLO26-nano classification model (`yolo26n-cls`, ~1.5M parameters) was fine-tuned on the
resulting dataset of 4,236 training and 1,051 validation crops at 224×224 resolution, with
early stopping. The model converged almost immediately — best validation accuracy was
reached at epoch 5, and training halted at epoch 20 after the patience window expired.
Total training time on a laptop GPU (RTX 5050) was under one minute.

The final model achieves **99.5% top-1 accuracy** on the validation set: 5
misclassifications out of 1,051 crops, scattered across five different classes with no
systematic pattern, several of them at low prediction confidence (which downstream game
logic can treat as "uncertain"). A confusion we specifically anticipated — the digit 6
and the digit 9, which are the same glyph rotated 180° — did not materialize (6: 44/44,
9: 57/58, with the single 9-error going to class 5), indicating the deck's design carries
sufficient orientation cues.

Even the smallest class survived the imbalance in the data: `stop` had 808 crops while
`super_taki` had only 86, yet super_taki scored 17/17 on validation.

## Honest Limitations

The validation crops, while never seen during training, come from the same photo sessions
as the training crops — the same physical deck, the same two backgrounds, similar
lighting. The 99.5% figure should therefore be read as an upper bound; accuracy on
frames from actual game video, with motion blur, occlusion by hands, and varied viewing
angles, will be lower and remains the true test. Class balance is uneven (a ~9:1 ratio
between the largest and smallest class), and one card type of the physical deck (the digit
2) was absent from the photo dump altogether and will need to be captured before the
classifier can be considered complete.

## Why This Matters

The broader lesson of this phase is compositional: **models can amortize labeling
effort across a pipeline**. The 142 hand-labeled frames that trained the detector were,
in effect, spent twice — once to solve localization, and a second time, for free, to
manufacture a 5,287-image classification dataset. As the pipeline grows (card-to-player
assignment, game-state tracking), the same principle applies: each solved stage becomes
scaffolding that cheapens the next.

---
*Artifacts: `scripts/build_classifier_dataset.py` (auto-labeling pipeline),
`src/train_classifier.py` (training wrapper), `models/classifier.pt` (trained weights),
`outputs/runs/classify/` (training curves and confusion matrix).*
