"""FRAME -> CLEAN OBSERVATION. All pixel pragmatism lives here.

Pure functions of (frame detections, TableLayout). Nothing in this module
mutates game state. The filter chain (docs/AI_prompt2.txt Part 2):

  confidence gate -> duplicate suppression -> pile split ->
  exclusive band assignment -> neighbour/ghost rule -> belief smoothing
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from src.taki.rules import WILDS, card_name

CLASSIFIER_MIN_CONF = 0.55   # below this a classification is not information
DEDUP_SAME_IOU = 0.40        # same-label overlap = one card seen twice
DEDUP_ANY_IOU = 0.65         # near-total overlap = one card, labels disagree
GHOST_LINK_DIAG = 1.7        # hand cards chain within this many diagonals
BELIEF_WINDOW = 5            # frames of modal smoothing


def center(d: dict) -> tuple[float, float]:
    x1, y1, x2, y2 = d["xyxy"]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def det_name(d: dict) -> str:
    return card_name(d.get("color"), d["type"])


def _iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["xyxy"]
    bx1, by1, bx2, by2 = b["xyxy"]
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter == 0:
        return 0.0
    ar_a = (ax2 - ax1) * (ay2 - ay1)
    ar_b = (bx2 - bx1) * (by2 - by1)
    return inter / (ar_a + ar_b - inter)


def clean_cards(dets: list[dict]) -> list[dict]:
    """Confidence gate + duplicate suppression."""
    cards = [d for d in dets if d["cls"] == "card" and "type" in d
             and d.get("type_conf", 0) >= CLASSIFIER_MIN_CONF]
    keep: list[dict] = []
    for d in sorted(cards, key=lambda d: -d.get("conf", 0)):
        dup = any(
            (_iou(k, d) > DEDUP_SAME_IOU
             and k.get("type") == d.get("type") and k.get("color") == d.get("color"))
            or _iou(k, d) > DEDUP_ANY_IOU
            for k in keep)
        if not dup:
            keep.append(d)
    return keep


def largest_chain(ds: list[dict], diag: float) -> list[dict]:
    """Neighbour rule: a hand is one contiguous row; keep the largest
    chain-connected group, drop ghosts (glare, reflections, stray boxes)."""
    if len(ds) <= 1:
        return ds
    cs = [center(d) for d in ds]
    parent = list(range(len(ds)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    link = diag * GHOST_LINK_DIAG
    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            if math.dist(cs[i], cs[j]) <= link:
                parent[find(i)] = find(j)
    groups: dict[int, list[dict]] = {}
    for i, d in enumerate(ds):
        groups.setdefault(find(i), []).append(d)
    return max(groups.values(),
               key=lambda g: (len(g), sum(d.get("conf", 0) for d in g)))


@dataclass
class Observation:
    """One frame, cleaned and split into regions."""
    hands: dict[str, list[str]]          # per-seat sorted card names
    hand_dets: dict[str, list[dict]]
    pile_top: str | None                 # card name on the discard spot
    draw_pile_seen: bool


def observe(dets: list[dict], layout) -> Observation:
    """The full filter chain for one frame."""
    cards = clean_cards(dets)
    hand_dets: dict[str, list[dict]] = {p: [] for p in layout.turn_order}
    pile: list[dict] = []
    for d in cards:
        c = center(d)
        if math.dist(c, layout.discard_anchor) <= layout.pile_radius:
            pile.append(d)
            continue
        if math.dist(c, layout.draw_anchor) <= layout.pile_radius * 0.8:
            continue
        owners = [p for p, b in layout.bands.items() if b.contains(c)]
        if owners:
            owner = min(owners, key=lambda p: layout.bands[p].cross_dist(c))
            hand_dets[owner].append(d)
    hands = {}
    for p, ds in hand_dets.items():
        hand_dets[p] = largest_chain(ds, layout.diag)
        hands[p] = sorted(det_name(d) for d in hand_dets[p])
    top = None
    if pile:
        best = max(pile, key=lambda d: d.get("type_conf", 0))
        top = det_name(best)
    return Observation(
        hands=hands,
        hand_dets=hand_dets,
        pile_top=top,
        draw_pile_seen=any(d["cls"] == "upside" for d in dets),
    )


@dataclass
class Belief:
    """Stable hands: the modal observation over a short window, so a frame
    where an arm hides a row cannot blank the state."""
    players: list[str]
    window: dict[str, deque] = field(default_factory=dict)

    def __post_init__(self):
        self.window = {p: deque(maxlen=BELIEF_WINDOW) for p in self.players}

    def fold(self, obs: Observation) -> dict[str, list[str]]:
        stable = {}
        for p in self.players:
            self.window[p].append(tuple(obs.hands.get(p, [])))
            w = list(self.window[p])
            best = max(set(w), key=lambda t: (w.count(t),
                                              max(i for i, x in enumerate(w) if x == t)))
            stable[p] = list(best)
        return stable

    def count(self, player: str) -> int:
        w = self.window[player]
        if not w:
            return 0
        return sorted(len(t) for t in w)[len(w) // 2]

    def latest_count(self, player: str) -> int:
        w = self.window[player]
        return len(w[-1]) if w else 0

    def latest(self, player: str) -> list[str]:
        w = self.window[player]
        return list(w[-1]) if w else []

    def flush(self) -> None:
        for q in self.window.values():
            q.clear()
