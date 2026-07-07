"""Per-player state parser: who sits where, what they hold, whose turn it is.

Builds on the game-state layer to produce, for every frame, the structure the
LLM recommender needs:

    player_1: [red_3, green_open_taki, change_color, ...]
    player_2: [red_7, yellow_open_taki, ...]
    last_card / active_color / direction / current_player / pending_draw

How it works
------------
1. SEAT ANCHORING — hand-cluster centroids from the first ANCHOR_FRAMES frames
   are pooled and clustered; the resulting stable centers become player seats
   (player_1, player_2, ... ordered by angle around the table). Seats are
   FIXED for the rest of the video.
2. PER-FRAME ASSIGNMENT — each frame's card clusters are assigned to the
   nearest seat; the cluster's classified cards become that player's hand
   ("<color>_<type>", wilds keep their bare type name).
3. PLAY ATTRIBUTION — when the discard top changes (a play event from
   GameState), the player whose smoothed hand count dropped is the one who
   played. The next current_player advances from them in the active
   direction, honoring stop skips.

    python src/state_parser.py --detections outputs/detections_6229/detections.json

Outputs:
    outputs/player_state.json   (per-frame timeline + attributed events)
    outputs/llm_prompt.txt      (rules + final state, ready to paste into an LLM)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

# allow running as a plain script (python src/state_parser.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game_state import (
    GameState,
    _center,
    cluster_cards,
    split_hands_and_discard,
)

ANCHOR_FRAMES = 40      # frames used to establish seat positions
COUNT_WINDOW = 5        # frames of hand-count smoothing around play events
WILDS = {"super_taki", "change_color"}


def card_name(d: dict) -> str:
    t = d.get("type", "card")
    if t in WILDS:
        return t
    return f"{d.get('color', 'unknown')}_{t}"


def _centroid(cluster: list[dict]) -> tuple[float, float]:
    pts = [_center(d) for d in cluster]
    return (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))


# ------------------------------------------------------------------ seats

def _kmeans(points: list[tuple[float, float]], k: int, iters: int = 25):
    """Tiny deterministic k-means (farthest-point init) for seat centers."""
    pts = points[:]
    centers = [pts[0]]
    while len(centers) < k:  # farthest-point initialization
        centers.append(max(pts, key=lambda p: min(math.dist(p, c) for c in centers)))
    for _ in range(iters):
        groups: list[list] = [[] for _ in range(k)]
        for p in pts:
            groups[min(range(k), key=lambda i: math.dist(p, centers[i]))].append(p)
        new = [
            (sum(x for x, _ in g) / len(g), sum(y for _, y in g) / len(g)) if g else centers[i]
            for i, g in enumerate(groups)
        ]
        if new == centers:
            break
        centers = new
    return centers


def anchor_seats(frames: list[dict], expected: int | None = None,
                 min_hand: int = 1, max_hand: int = 99) -> list[dict]:
    """Establish fixed player seats.

    Uses only frames whose hand-cluster count equals `expected` (the player
    count, if known) or the video's modal count — those are the correctly
    segmented frames. `min_hand`/`max_hand` filter clusters that cannot be
    hands: a real game's played-cards HISTORY ROW grows past any hand size
    and would otherwise bridge into (or impersonate) a player's hand, and
    singleton clusters are usually a card mid-play.
    """
    per_frame = []
    counts = Counter()
    for fr in frames:
        hands, _, _ = split_hands_and_discard(fr["detections"])
        hands = [h for h in hands if min_hand <= len(h) <= max_hand]
        per_frame.append(hands)
        if hands:
            counts[len(hands)] += 1
    if not counts:
        return []
    modal = expected or counts.most_common(1)[0][0]
    if counts.get(modal, 0) == 0:
        raise SystemExit(
            f"no frame shows exactly {modal} well-formed hands "
            f"(distribution: {dict(sorted(counts.items()))})"
        )

    points = [
        c
        for hands in per_frame
        if len(hands) == modal
        for c in (_centroid(cl) for cl in hands)
    ]
    if expected is not None:
        # player count is known: k-means the pooled centroids into exactly
        # k seats. Chain clustering can merge two adjacent seats when their
        # per-frame centroids drift toward each other; k-means cannot.
        centers = _kmeans(points, expected)
    else:
        centroids = [{"xyxy": [c[0] - 1, c[1] - 1, c[0] + 1, c[1] + 1]} for c in points]
        seat_clusters = cluster_cards(centroids, link_factor=80.0)
        seat_clusters = sorted(seat_clusters, key=len, reverse=True)[:modal]
        centers = [_centroid(c) for c in seat_clusters]
    cx = sum(x for x, _ in centers) / len(centers)
    cy = sum(y for _, y in centers) / len(centers)
    order = sorted(
        range(len(centers)),
        key=lambda i: math.atan2(centers[i][1] - cy, centers[i][0] - cx),
    )
    return [
        {"player": f"player_{s + 1}", "anchor": [round(centers[i][0]), round(centers[i][1])]}
        for s, i in enumerate(order)
    ]


def assign_hands(frame_dets: list[dict], seats: list[dict]) -> dict[str, list[str]]:
    """Assign each card (excluding the discard cluster) to its nearest seat.

    Per-card assignment is robust to cluster under-segmentation: two hands
    merging into one cluster cannot shift cards to the wrong seat.
    """
    hands, discard, _ = split_hands_and_discard(frame_dets)
    result = {s["player"]: [] for s in seats}
    if not seats:
        return result
    # cards further from every seat than this are ignored (mid-table noise)
    min_seat_gap = min(
        (math.dist(a["anchor"], b["anchor"])
         for i, a in enumerate(seats) for b in seats[i + 1:]),
        default=1e9,
    )
    cutoff = max(min_seat_gap * 0.7, 250.0)
    for cl in hands:
        for d in cl:
            if "type" not in d:
                continue
            c = _center(d)
            seat = min(seats, key=lambda s: math.dist(s["anchor"], c))
            if math.dist(seat["anchor"], c) <= cutoff:
                result[seat["player"]].append(card_name(d))
    for p in result:
        result[p].sort()
    return result


# ------------------------------------------------------------------ parsing

def parse(frames: list[dict]) -> dict:
    seats = anchor_seats(frames)
    if not seats:
        raise SystemExit("no player seats could be anchored from the opening frames")

    gs = GameState()
    timeline = []
    counts_history: list[dict[str, int]] = []

    for fr in frames:
        n_events_before = len(gs.events)
        gs.update(fr["frame"], fr["detections"])
        hands = assign_hands(fr["detections"], seats)
        counts_history.append({p: len(cs) for p, cs in hands.items()})
        timeline.append(
            {
                "frame": fr["frame"],
                "hands": hands,
                "last_card": gs.last_card,
                "active_color": gs.active_color,
                "direction": gs.direction,
                "pending_draw": gs.pending_draw,
                "event": gs.events[-1]["card"] if len(gs.events) > n_events_before else None,
            }
        )

    # ---- attribute each play event to the player whose hand shrank
    frame_idx = {t["frame"]: i for i, t in enumerate(timeline)}

    def median_counts(lo: int, hi: int) -> dict[str, int]:
        window = counts_history[max(0, lo):max(1, hi)]
        return {
            p: sorted(c[p] for c in window)[len(window) // 2]
            for p in counts_history[0]
        } if window else {}

    players_ring = [s["player"] for s in seats]

    def next_player(current: str, direction: str, skip: bool) -> str:
        step = 1 if direction == "CW" else -1
        i = players_ring.index(current)
        i = (i + step) % len(players_ring)
        if skip:
            i = (i + step) % len(players_ring)
        return players_ring[i]

    current_player = None
    for ev in gs.events:
        i = frame_idx.get(ev["frame"])
        if i is None:
            continue
        before = median_counts(i - COUNT_WINDOW, i)
        after = median_counts(i + 1, i + 1 + COUNT_WINDOW)
        drops = {p: before.get(p, 0) - after.get(p, 0) for p in before}
        played_by = max(drops, key=drops.get) if drops and max(drops.values()) >= 1 else None
        ev["played_by"] = played_by
        if played_by is not None:
            skip = ev["card"]["type"] == "stop"
            current_player = next_player(played_by, ev["state"]["direction"], skip)
        ev["next_player"] = current_player

    # ---- write current_player forward through the timeline
    cur = None
    ev_by_frame = {e["frame"]: e for e in gs.events}
    for t in timeline:
        if t["frame"] in ev_by_frame:
            cur = ev_by_frame[t["frame"]]["next_player"]
        t["current_player"] = cur

    return {
        "seats": seats,
        "players": len(seats),
        "events": gs.events,
        "timeline": timeline,
        "final_state": {**gs.snapshot(), "current_player": cur,
                        "hands": timeline[-1]["hands"] if timeline else {}},
    }


# ------------------------------------------------------------------ LLM feed

def build_llm_prompt(state: dict, rules_path: str = "docs/taki_rules.txt") -> str:
    with open(rules_path) as f:
        rules = f.read()
    fs = state["final_state"]
    lines = [
        "You are a TAKI game advisor. Below are the full rules, then the current",
        "game state extracted by a computer-vision system. Recommend the best",
        "legal play for the current player and explain briefly why.",
        "",
        "==== RULES ====",
        rules,
        "==== CURRENT GAME STATE ====",
        f"players: {state['players']}",
        f"direction: {fs['direction']}",
        f"current_player: {fs.get('current_player') or 'unknown'}",
        f"last_card: {fs['last_card']}",
        f"active_color: {fs['active_color'] or 'undeclared (wild on top)'}",
        f"pending_draw: {fs['pending_draw']}",
        "hands:",
    ]
    for p, cards in fs.get("hands", {}).items():
        lines.append(f"  {p} ({len(cards)} cards): {', '.join(cards) if cards else '(none visible)'}")
    lines += ["", "==== TASK ====",
              "What is the best play for the current player? Answer with the card",
              "to play (or 'draw'), any color declaration if a wild is played,",
              "and a one-paragraph justification."]
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def main(argv=None):
    p = argparse.ArgumentParser(description="Parse per-player TAKI state from detections.")
    p.add_argument("--detections", default="outputs/detections_6229/detections.json")
    p.add_argument("--out", default="outputs/player_state.json")
    p.add_argument("--prompt-out", default="outputs/llm_prompt.txt")
    args = p.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    state = parse(frames)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(state, f, indent=2)
    prompt = build_llm_prompt(state)
    with open(args.prompt_out, "w") as f:
        f.write(prompt)

    print(f"seats: {[(s['player'], s['anchor']) for s in state['seats']]}")
    print(f"events attributed: "
          f"{sum(1 for e in state['events'] if e.get('played_by'))}/{len(state['events'])}")
    for e in state["events"][:12]:
        c = e["card"]
        print(f"  {e['frame']}: {c['color']} {c['type']:<17} "
              f"by {e.get('played_by') or '?':<9} -> next {e.get('next_player') or '?'}")
    print(f"player state -> {args.out}")
    print(f"LLM prompt   -> {args.prompt_out}")


if __name__ == "__main__":
    main()
