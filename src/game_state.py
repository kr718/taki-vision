"""Game-state layer: turn per-frame detections into a TAKI game timeline.

Consumes the detections JSON written by main.py (each detection already has
type/color from the classifier + color stages) and reconstructs:

  - number of players  = number of spatial card clusters (one cluster = hand)
  - per-hand card counts and positions (ordered by angle around the table,
    so "next player" in CW/CCW direction is geometrically defined)
  - the discard pile   = card cluster nearest the face-down draw pile
  - last card / active color, direction, plus_2 accumulation, stop skips

Rules reference: docs/taki_rules.txt (also written for LLM consumption).

    python src/game_state.py --detections outputs/detections/detections.json

Output: outputs/game_state.json — a timeline of play events plus the final
state, ready to be paired with the rules file in an LLM prompt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

MULTI = {"super_taki", "change_color"}


# ---------------------------------------------------------------- clustering

def _center(d):
    x1, y1, x2, y2 = d["xyxy"]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def cluster_cards(cards: list[dict], link_factor: float = 1.3) -> list[list[dict]]:
    """Group card detections into spatial clusters (union-find).

    Two cards link when their centers are closer than link_factor x the
    median card diagonal — near-touching cards form one hand. 1.3 calibrated
    on IMG_6229 (4 hands): 1.6 chained separate hands together, <1.1
    over-split rows.
    """
    if not cards:
        return []
    diags = [math.dist((d["xyxy"][0], d["xyxy"][1]), (d["xyxy"][2], d["xyxy"][3]))
             for d in cards]
    eps = sorted(diags)[len(diags) // 2] * link_factor

    parent = list(range(len(cards)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    centers = [_center(d) for d in cards]
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            if math.dist(centers[i], centers[j]) < eps:
                parent[find(i)] = find(j)

    groups: dict[int, list[dict]] = {}
    for i, d in enumerate(cards):
        groups.setdefault(find(i), []).append(d)
    return list(groups.values())


def split_hands_and_discard(dets: list[dict]) -> tuple[list[list[dict]], list[dict] | None, dict | None]:
    """Return (hand clusters, discard cluster, draw-pile detection).

    The discard pile is the card cluster whose center is nearest the
    face-down draw pile ("upside"); with no draw pile detected, the cluster
    nearest the mean of all card centers (table middle) is used.
    """
    cards = [d for d in dets if d["cls"] == "card"]
    upside = next((d for d in dets if d["cls"] == "upside"), None)
    clusters = cluster_cards(cards)
    if not clusters:
        return [], None, upside

    if upside is not None:
        anchor = _center(upside)
    else:
        all_centers = [_center(d) for d in cards]
        anchor = (sum(x for x, _ in all_centers) / len(all_centers),
                  sum(y for _, y in all_centers) / len(all_centers))

    def cluster_center(cl):
        pts = [_center(d) for d in cl]
        return (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))

    discard = min(clusters, key=lambda cl: math.dist(cluster_center(cl), anchor))
    hands = [cl for cl in clusters if cl is not discard]
    return hands, discard, upside


def discard_top(discard: list[dict] | None) -> dict | None:
    """Best guess for the visible top of the discard pile."""
    if not discard:
        return None
    typed = [d for d in discard if "type" in d]
    if not typed:
        return None
    d = max(typed, key=lambda d: d.get("type_conf", 0))
    return {"type": d["type"], "color": d.get("color", "unknown")}


# ---------------------------------------------------------------- game state

class GameState:
    """Tracks the evolving TAKI state across frames of detections."""

    #: a new discard top must persist this many consecutive frames to count
    PERSISTENCE = 2
    #: a REVERSION (back to the previous top) needs much longer persistence —
    #: two overlapping pile cards can flip-flop in the per-frame estimate,
    #: producing A->B->A->B noise that no real game generates
    REVERT_PERSISTENCE = 8

    def __init__(self):
        self.direction = "CW"
        self.pending_draw = 0
        self.active_color: str | None = None
        self.last_card: dict | None = None
        self.prev_card: dict | None = None
        self.players = 0
        self.hands: list[dict] = []
        self.events: list[dict] = []
        self._candidate: dict | None = None
        self._candidate_streak = 0
        self._player_counts: Counter = Counter()

    # ---- helpers

    def _hand_summaries(self, hands, frame_shape=None):
        """Hands ordered by angle around the table center -> stable seating."""
        if not hands:
            return []
        pts = [[_center(d) for d in cl] for cl in hands]
        centers = [(sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p))
                   for p in pts]
        cx = sum(x for x, _ in centers) / len(centers)
        cy = sum(y for _, y in centers) / len(centers)
        order = sorted(
            range(len(hands)),
            key=lambda i: math.atan2(centers[i][1] - cy, centers[i][0] - cx),
        )
        return [
            {
                "seat": s,
                "position": [round(centers[i][0]), round(centers[i][1])],
                "cards_in_hand": len(hands[i]),
            }
            for s, i in enumerate(order)
        ]

    def _apply_effects(self, card: dict, frame: str):
        """Update direction / pending_draw / active color for a played card."""
        t, c = card["type"], card["color"]
        effects = []
        if t == "change_direction":
            self.direction = "CCW" if self.direction == "CW" else "CW"
            effects.append(f"direction -> {self.direction}")
        if t == "stop":
            effects.append("next player skipped")
        if t == "plus_2":
            self.pending_draw += 2
            effects.append(f"pending draw -> {self.pending_draw}")
        elif self.pending_draw:
            # any non-plus_2 play means the chain resolved (someone drew)
            effects.append(f"plus_2 chain resolved ({self.pending_draw} drawn)")
            self.pending_draw = 0
        if t in MULTI:
            # wild: active color unknown until the next colored card lands
            self.active_color = None
            effects.append("wild played - awaiting declared color")
        elif c not in ("unknown", "multi"):
            self.active_color = c
        return effects

    # ---- main per-frame update

    def update(self, frame_name: str, dets: list[dict]):
        hands, discard, upside = split_hands_and_discard(dets)
        self.hands = self._hand_summaries(hands)
        self._player_counts[len(self.hands)] += 1
        self.players = self._player_counts.most_common(1)[0][0]

        top = discard_top(discard)
        if top is None or top == self.last_card:
            self._candidate, self._candidate_streak = None, 0
            return

        # new top must persist PERSISTENCE frames (filters flicker/occlusion);
        # a reversion to the previous top needs REVERT_PERSISTENCE frames
        if top == self._candidate:
            self._candidate_streak += 1
        else:
            self._candidate, self._candidate_streak = top, 1
        needed = self.REVERT_PERSISTENCE if top == self.prev_card else self.PERSISTENCE
        if self._candidate_streak < needed:
            return

        effects = self._apply_effects(top, frame_name)
        self.prev_card = self.last_card
        self.last_card = top
        self.events.append(
            {
                "frame": frame_name,
                "event": "play",
                "card": top,
                "effects": effects,
                "state": self.snapshot(),
            }
        )
        self._candidate, self._candidate_streak = None, 0

    def snapshot(self) -> dict:
        return {
            "players": self.players,
            "hands": self.hands,
            "direction": self.direction,
            "last_card": self.last_card,
            "active_color": self.active_color,
            "pending_draw": self.pending_draw,
        }


# ------------------------------------------------------------------ CLI

def run(detections_path: str, out_path: str) -> dict:
    with open(detections_path) as f:
        frames = json.load(f)

    gs = GameState()
    for fr in frames:
        gs.update(fr["frame"], fr["detections"])

    result = {
        "rules": "docs/taki_rules.txt",
        "frames_processed": len(frames),
        "final_state": gs.snapshot(),
        "events": gs.events,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Processed {len(frames)} frames -> {len(gs.events)} play events")
    print(f"Players detected: {gs.snapshot()['players']}")
    for e in gs.events:
        card = e["card"]
        fx = f"  [{'; '.join(e['effects'])}]" if e["effects"] else ""
        print(f"  {e['frame']}: {card['color']} {card['type']}{fx}")
    print(f"Game state -> {out_path}")
    return result


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reconstruct TAKI game state from detections.")
    p.add_argument("--detections", default="outputs/detections/detections.json")
    p.add_argument("--out", default="outputs/game_state.json")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    run(args.detections, args.out)


if __name__ == "__main__":
    main()
