"""SETUP-TIME ANCHORING. Runs once over the video, returns a frozen
TableLayout the play loop never edits (docs/AI_prompt2.txt Part 2):

  - per-seat one-dimensional hand BANDS (robust-trimmed, growth sized
    for a +4 draw)
  - draw-pile and discard-pile anchors (discard from the EARLY window)
  - the clockwise turn ring, top-most player first
  - the all-8 REGISTRATION gate: play cannot begin until every hand
    reads 8 (earliest near-perfect window, grace period for a perfect one,
    short hands padded with unknown_card, long hands trimmed by confidence)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.taki.perception import center, clean_cards, det_name
from src.taki.rules import STARTING_HAND, UNKNOWN

BAND_CROSS_TOL = 0.7     # band half-width across its axis (diagonals)
BAND_ALONG_GROWTH = 4.5  # extension along the axis (fits a +4 draw)
HAND_MIN, HAND_MAX = 3, 10   # a cluster outside this cannot be a hand
REG_WINDOW = 3           # frames an all-8 read must persist
REG_GRACE = 60           # frames a near-perfect window waits for a perfect one


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ------------------------------------------------------------- clustering

def cluster(cards: list[dict], link: float) -> list[list[dict]]:
    """Union-find chain clustering of card centers."""
    if not cards:
        return []
    cs = [center(d) for d in cards]
    parent = list(range(len(cards)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            if math.dist(cs[i], cs[j]) < link:
                parent[find(i)] = find(j)
    out: dict[int, list[dict]] = {}
    for i, d in enumerate(cards):
        out.setdefault(find(i), []).append(d)
    return list(out.values())


def _kmeans(points, k, iters=25):
    """Deterministic k-means (farthest-point init) - adjacent seats cannot
    chain-merge the way single-linkage clustering does."""
    centers = [points[0]]
    while len(centers) < k:
        centers.append(max(points, key=lambda p: min(math.dist(p, c) for c in centers)))
    for _ in range(iters):
        groups = [[] for _ in range(k)]
        for p in points:
            groups[min(range(k), key=lambda i: math.dist(p, centers[i]))].append(p)
        new = [(sum(x for x, _ in g) / len(g), sum(y for _, y in g) / len(g)) if g else centers[i]
               for i, g in enumerate(groups)]
        if new == centers:
            break
        centers = new
    return centers


# ------------------------------------------------------------------ bands

class Band:
    """One-dimensional hand area: fixed across its axis, extendable along."""

    def __init__(self, cards: list[dict], diag: float):
        centers_ = [center(d) for d in cards]
        xs = [x for x, _ in centers_]
        ys = [y for _, y in centers_]
        self.axis = "h" if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else "v"
        # ROBUST TRIM: merged-cluster frames must not bloat the band until
        # it swallows a neighbouring hand
        cross_vals = ys if self.axis == "h" else xs
        med = _median(cross_vals)
        keep = [(x, y) for (x, y), cv in zip(centers_, cross_vals)
                if abs(cv - med) <= diag * 0.8] or centers_
        xs = [x for x, _ in keep]
        ys = [y for _, y in keep]
        cross_t = BAND_CROSS_TOL * diag
        along_t = BAND_ALONG_GROWTH * diag
        if self.axis == "h":
            self.cross_lo, self.cross_hi = min(ys) - cross_t, max(ys) + cross_t
            self.along_lo, self.along_hi = min(xs) - along_t, max(xs) + along_t
        else:
            self.cross_lo, self.cross_hi = min(xs) - cross_t, max(xs) + cross_t
            self.along_lo, self.along_hi = min(ys) - along_t, max(ys) + along_t
        self.center = (sum(xs) / len(xs), sum(ys) / len(ys))

    def contains(self, c) -> bool:
        cross, along = (c[1], c[0]) if self.axis == "h" else (c[0], c[1])
        return (self.cross_lo <= cross <= self.cross_hi
                and self.along_lo <= along <= self.along_hi)

    def cross_dist(self, c) -> float:
        cross = c[1] if self.axis == "h" else c[0]
        return abs(cross - (self.cross_lo + self.cross_hi) / 2)


# ----------------------------------------------------------------- layout

@dataclass
class TableLayout:
    turn_order: list[str]
    bands: dict[str, Band]
    draw_anchor: tuple[float, float]
    discard_anchor: tuple[float, float]
    pile_radius: float
    diag: float
    warnings: list[str] = field(default_factory=list)


def build_layout(frames: list[dict], expected_players: int | None = None) -> TableLayout:
    warnings: list[str] = []

    diags = [math.dist((d["xyxy"][0], d["xyxy"][1]), (d["xyxy"][2], d["xyxy"][3]))
             for fr in frames[:80] for d in fr["detections"] if d["cls"] == "card"]
    diag = _median(diags) if diags else 180.0
    link = diag * 1.3

    ups = [center(d) for fr in frames for d in fr["detections"] if d["cls"] == "upside"]
    if not ups:
        raise SystemExit("layout failed: draw pile never detected")
    draw = (_median([x for x, _ in ups]), _median([y for _, y in ups]))
    pile_radius = diag * 0.9

    # ---- seats from well-segmented frames anywhere in the video
    per_frame = []
    for fr in frames:
        cl = [c for c in cluster(clean_cards(fr["detections"]), link)
              if HAND_MIN <= len(c) <= HAND_MAX]
        per_frame.append(cl)
    from collections import Counter as _C
    counts = _C(len(cl) for cl in per_frame if cl)
    n = expected_players or (counts.most_common(1)[0][0] if counts else 0)
    if expected_players is None:
        warnings.append(f"player count auto-estimated as {n} - pass players= to pin it")
    if n < 2:
        raise SystemExit("layout failed: fewer than 2 hands found")

    points = [center(d) for cl in per_frame if len(cl) == n
              for grp in cl for d in grp]
    seats = _kmeans(points, n)

    # ---- one band per seat from that seat's cards in the good frames
    pooled: dict[int, list[dict]] = {i: [] for i in range(n)}
    for cl in per_frame:
        if len(cl) != n:
            continue
        for grp in cl:
            gx = sum(x for x, _ in map(center, grp)) / len(grp)
            gy = sum(y for _, y in map(center, grp)) / len(grp)
            i = min(range(n), key=lambda i: math.dist(seats[i], (gx, gy)))
            pooled[i].extend(grp)

    # ring: order seats by angle, rotate so the TOP-MOST hand is first
    cx = sum(x for x, _ in seats) / n
    cy = sum(y for _, y in seats) / n
    order = sorted(range(n), key=lambda i: math.atan2(seats[i][1] - cy, seats[i][0] - cx))
    top_i = min(order, key=lambda i: seats[i][1])
    order = order[order.index(top_i):] + order[:order.index(top_i)]
    bands: dict[str, Band] = {}
    for num, i in enumerate(order, start=1):
        cards = pooled[i] or [{"xyxy": [seats[i][0] - diag, seats[i][1] - diag,
                                        seats[i][0] + diag, seats[i][1] + diag]}]
        bands[f"player_{num}"] = Band(cards, diag)

    # ---- discard anchor from the EARLY window (the start card sits alone
    # on the true spot; mid-game tosses land offset)
    def collect(seg):
        out = []
        for fr in seg:
            for d in fr["detections"]:
                if d["cls"] != "card":
                    continue
                c = center(d)
                if not (pile_radius * 0.6 < math.dist(c, draw) <= pile_radius * 3.5):
                    continue
                if any(b.contains(c) for b in bands.values()):
                    continue
                out.append(c)
        return out

    cand = collect(frames[:max(30, len(frames) // 5)])
    if len(cand) < 5:
        warnings.append("discard anchor: few early sightings - using whole video")
        cand = collect(frames)
    discard = ((_median([x for x, _ in cand]), _median([y for _, y in cand]))
               if cand else (draw[0] + pile_radius * 1.6, draw[1]))

    return TableLayout(turn_order=list(bands), bands=bands, draw_anchor=draw,
                       discard_anchor=discard, pile_radius=pile_radius,
                       diag=diag, warnings=warnings)


# ------------------------------------------------------------ registration

def register(frames: list[dict], layout: TableLayout,
             observe_fn) -> tuple[int, dict[str, list[str]], list[str]]:
    """The all-8 gate. Returns (registration frame, starting hands, warnings).

    Counts come from per-band card assignment (raw clustering chains during
    dealing). Earliest near-perfect window wins, with a grace period for a
    perfect one. Hands are then forced to exactly 8: short ones padded with
    unknown_card, long ones trimmed by lowest classification confidence.
    """
    warnings: list[str] = []
    tolerable = max(1, len(layout.turn_order) // 2)
    best = None          # (dev, frame, obs)
    first_tol = None
    hits = 0
    for i, fr in enumerate(frames):
        obs = observe_fn(fr["detections"], layout)
        dev = sum(abs(len(cs) - STARTING_HAND) for cs in obs.hands.values())
        if best is None or dev < best[0]:
            best = (dev, i, obs)
        if dev == 0:
            hits += 1
            if hits >= REG_WINDOW:
                return i, _force_eight(obs, warnings), warnings
        else:
            hits = 0
        if dev <= tolerable and i >= REG_WINDOW and first_tol is None:
            first_tol = (dev, i, obs)
        if first_tol is not None and i >= first_tol[1] + REG_GRACE:
            dev, ti, tobs = first_tol
            warnings.append(f"registration at frame {ti} with deviation {dev} "
                            f"(no perfect all-{STARTING_HAND} window appeared)")
            return ti, _force_eight(tobs, warnings), warnings
    dev, bi, bobs = best
    warnings.append(f"registration fallback: best frame {bi} deviation {dev}")
    return bi, _force_eight(bobs, warnings), warnings


def _force_eight(obs, warnings: list[str]) -> dict[str, list[str]]:
    hands: dict[str, list[str]] = {}
    for p, cards in obs.hands.items():
        cards = list(cards)
        if len(cards) < STARTING_HAND:
            missing = STARTING_HAND - len(cards)
            warnings.append(f"{p}: {len(cards)} visible - padded with {missing} unknown_card")
            cards += [UNKNOWN] * missing
        elif len(cards) > STARTING_HAND:
            dets = sorted(obs.hand_dets[p], key=lambda d: -d.get("conf", 0))
            cards = sorted(det_name(d) for d in dets[:STARTING_HAND])
            warnings.append(f"{p}: over 8 - dropped the lowest-confidence reads")
        hands[p] = sorted(cards)
    return hands
