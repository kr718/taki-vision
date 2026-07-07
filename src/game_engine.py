"""TAKI game engine — the phased state machine that follows a whole game.

Flow (diagram: docs/game_flow.md, rules: docs/taki_rules.txt):

  SETUP  anchor the table layout ONCE: player seats (a hand is a horizontal
         or vertical row of close cards), a per-seat hand AREA (may expand if
         the player draws past 8 cards), the DRAW pile position, and the
         DISCARD pile position next to it. All anchors are fixed for the
         rest of the game.
  INIT   wait until the discard top is a COLORED card. An illegal/colorless
         start card (a wild) means a new card must be drawn — the engine
         waits and says so.
  PLAY   steady-state loop with per-CARD region assignment (no per-frame
         clustering): a card inside the discard region is the pile, a card
         inside a seat's area belongs to that hand, anything else (mid-play,
         an arm, glare) is ignored. Counters (players, per-player cards and
         counts, direction, pending plus_2, current player) are kept at all
         times; turn-end events fire on discard change (a play) or a hand
         count rising (a draw); action effects route the turn pointer.

Why anchored regions: per-frame clustering broke on real games — during
dealing all cards chain into one blob (which the old "discard = cluster
nearest the draw pile" rule swallowed whole), and mid-game the discard
jumped between the middle card and hand cards. Fixed anchors kill both.

    python src/game_engine.py --detections outputs/detections_6248/detections.json --players 4

Outputs one frame_XXXXX.txt per frame to --out-dir (default outputs/game_log),
in the same format annotate_video.py --recommendations overlays on the video.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game_state import _center, split_hands_and_discard
from src.recommend import WILDS, legal_plays, rank_plays
from src.state_parser import anchor_seats, card_name

EXPECTED_HAND_AT_START = 8   # rules section 1 (soft check - warns, not fatal)
SETUP_WINDOW = 10            # frames aggregated for the setup report
SMOOTH_WINDOW = 5            # frames of median smoothing on hand counts
TOP_PERSISTENCE = 2          # frames a new discard top must persist
REVERT_PERSISTENCE = 8       # frames for a reversion (A->B->A pile flicker)
SEAT_RADIUS_GROWTH = 1.30    # hand areas may expand as a player draws cards
SEAT_RADIUS_FLOOR = 180.0    # px - minimum hand-area radius


class Phase(Enum):
    SETUP = "SETUP"
    INIT = "INIT"
    PLAY = "PLAY"


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


class GameEngine:
    """Holds the full game state and advances it one frame at a time."""

    # ------------------------------------------------------------- SETUP

    def __init__(self, frames: list[dict], open_taki_closed: bool = True,
                 expected_players: int | None = None):
        self.phase = Phase.SETUP
        self.frames = frames
        self.open_taki_closed = open_taki_closed

        # --- seats: anchored once from well-segmented frames (3..10 cards;
        #     bigger clusters are merged groups, singletons are mid-play)
        self.seats = anchor_seats(frames, expected=expected_players,
                                  min_hand=3, max_hand=10)
        if not self.seats:
            raise SystemExit("SETUP failed: no player hands found in the video")
        self.players = len(self.seats)

        # --- per-seat hand AREA: learned from the anchor frames, generous
        #     growth factor so the area can expand when the player draws
        self._seat_radius = self._learn_seat_radii(frames)

        # --- pile anchors: draw pile from the upside detections; discard =
        #     where non-hand cards live right next to it. Fixed from here on.
        self.draw_anchor, self.discard_anchor, self._pile_radius = \
            self._anchor_piles(frames)

        # first player = the TOP-MOST hand; ring is clockwise by table angle
        top_seat = min(self.seats, key=lambda s: s["anchor"][1])
        ring = [s["player"] for s in self.seats]
        i = ring.index(top_seat["player"])
        self.turn_order = ring[i:] + ring[:i]

        self.current = self.turn_order[0]
        self.direction = "CW"
        self.pending_draw = 0
        self.active_color: str | None = None
        self.last_card: dict | None = None
        self.open_taki_color: str | None = None
        self.draw_pile_present = False
        self.hands: dict[str, list[str]] = {p: [] for p in self.turn_order}

        self._count_hist = {p: deque(maxlen=SMOOTH_WINDOW) for p in self.turn_order}
        # hand BELIEF: per-frame raw observations are noisy (an arm over a
        # row blanks it for a frame while detection is fine before/after);
        # the believed hand is the modal observation over a short window,
        # so the state never "loses" cards on single-frame dropouts
        self._hand_obs: dict[str, deque] = {p: deque(maxlen=SMOOTH_WINDOW)
                                            for p in self.turn_order}
        self._turn_start_counts: dict[str, int] = {}
        self._candidate: dict | None = None
        self._candidate_streak = 0
        self._prev_card: dict | None = None
        self.events: list[str] = []

        # setup report aggregated over several frames (frame 0 alone lies:
        # dealing may still be in progress)
        self.setup_counts = self._setup_report()

    def _learn_seat_radii(self, frames) -> dict[str, float]:
        """Per-seat hand-area radius from the well-segmented anchor frames."""
        dists: dict[str, list[float]] = {s["player"]: [] for s in self.seats}
        for fr in frames:
            hands, _, _ = split_hands_and_discard(fr["detections"])
            hands = [h for h in hands if 3 <= len(h) <= 10]
            if len(hands) != self.players:
                continue
            for cl in hands:
                cx = sum(x for x, _ in map(_center, cl)) / len(cl)
                cy = sum(y for _, y in map(_center, cl)) / len(cl)
                seat = min(self.seats, key=lambda s: math.dist(s["anchor"], (cx, cy)))
                dists[seat["player"]].extend(
                    math.dist(seat["anchor"], _center(d)) for d in cl)
        radii = {}
        for p, ds in dists.items():
            if ds:
                ds.sort()
                p95 = ds[min(len(ds) - 1, int(len(ds) * 0.95))]
                radii[p] = max(p95 * SEAT_RADIUS_GROWTH, SEAT_RADIUS_FLOOR)
            else:
                radii[p] = SEAT_RADIUS_FLOOR * 2
        return radii

    def _anchor_piles(self, frames):
        """Fixed draw-pile and discard-pile positions, learned once."""
        ups = [_center(d) for fr in frames for d in fr["detections"]
               if d["cls"] == "upside"]
        if not ups:
            raise SystemExit("SETUP failed: draw pile (upside) never detected")
        draw = (_median([x for x, _ in ups]), _median([y for _, y in ups]))

        # card size -> radius of a single pile spot
        diags = [math.dist((d["xyxy"][0], d["xyxy"][1]), (d["xyxy"][2], d["xyxy"][3]))
                 for fr in frames[:50] for d in fr["detections"] if d["cls"] == "card"]
        pile_radius = _median(diags) * 0.9 if diags else 200.0

        # discard anchor: card centers near the draw pile but outside every
        # hand area, pooled across the video -> median position
        cand = []
        for fr in frames:
            for d in fr["detections"]:
                if d["cls"] != "card":
                    continue
                c = _center(d)
                if math.dist(c, draw) > pile_radius * 3.5:
                    continue
                near_hand = any(
                    math.dist(c, s["anchor"]) <= self._seat_radius[s["player"]]
                    for s in self.seats)
                if not near_hand and math.dist(c, draw) > pile_radius * 0.6:
                    cand.append(c)
        if cand:
            discard = (_median([x for x, _ in cand]), _median([y for _, y in cand]))
        else:  # fallback: right next to the draw pile
            discard = (draw[0] + pile_radius * 1.6, draw[1])
        return draw, discard, pile_radius

    def _setup_report(self) -> dict[str, int]:
        """Median per-seat card counts over the first SETUP_WINDOW frames."""
        window: dict[str, list[int]] = {p: [] for p in self.turn_order}
        for fr in self.frames[:SETUP_WINDOW]:
            hands, _ = self._assign(fr["detections"])
            for p, cards in hands.items():
                window[p].append(len(cards))
        return {p: _median(v) if v else 0 for p, v in window.items()}

    # ------------------------------------------- per-card region assignment

    def _assign(self, dets) -> tuple[dict[str, list[str]], dict | None]:
        """Assign every classified card to a fixed region: discard / a seat.

        No per-frame clustering — a card inside the discard spot is the pile
        top, a card inside a seat's (expandable) area belongs to that hand,
        everything else is ignored (mid-play cards, arms, glare).
        """
        hands: dict[str, list[str]] = {p: [] for p in self.turn_order}
        pile: list[dict] = []
        for d in dets:
            if d["cls"] != "card" or "type" not in d:
                continue
            c = _center(d)
            if math.dist(c, self.discard_anchor) <= self._pile_radius:
                pile.append(d)
                continue
            if math.dist(c, self.draw_anchor) <= self._pile_radius * 0.8:
                continue  # sitting on the draw pile
            seat = min(self.seats, key=lambda s: math.dist(s["anchor"], c))
            if math.dist(seat["anchor"], c) <= self._seat_radius[seat["player"]]:
                hands[seat["player"]].append(card_name(d))
        for p in hands:
            hands[p].sort()

        top = None
        if pile:
            d = max(pile, key=lambda d: d.get("type_conf", 0))
            top = {"type": d["type"], "color": d.get("color", "unknown")}
        return hands, top

    # ------------------------------------------------------- turn helpers

    def _advance(self, skip: bool = False) -> None:
        step = 1 if self.direction == "CW" else -1
        i = self.turn_order.index(self.current)
        i = (i + step) % self.players
        if skip:
            i = (i + step) % self.players
        self.current = self.turn_order[i]
        self._turn_start_counts[self.current] = self._smoothed(self.current)

    def _smoothed(self, player: str) -> int:
        hist = self._count_hist[player]
        return _median(hist) if hist else 0

    # -------------------------------------------------------- PLAY events

    def _apply_play(self, card: dict) -> str:
        color, ctype = card.get("color"), card["type"]
        played_by = self.current
        note = ""

        if self.open_taki_color and color == self.open_taki_color:
            if ctype == "stop":
                self._advance(skip=True)
                self.open_taki_color = None
                note = "taki sequence ended on stop - next player skipped"
            else:
                note = f"continues open taki ({self.open_taki_color})"
        elif ctype == "change_direction":
            self.direction = "CCW" if self.direction == "CW" else "CW"
            self._advance()
            note = f"direction flipped -> {self.direction}"
        elif ctype == "stop":
            self._advance(skip=True)
            note = "next player skipped"
        elif ctype == "plus":
            note = "plus: same player plays again"
        elif ctype == "plus_2":
            self.pending_draw += 2
            self._advance()
            note = f"pending draw -> {self.pending_draw}"
        elif ctype in ("open_taki", "super_taki") and not self.open_taki_closed:
            self.open_taki_color = color if color not in (None, "multi") else self.active_color
            note = f"open taki started ({self.open_taki_color or 'color pending'})"
        else:
            if self.pending_draw:
                note = f"plus_2 chain resolved ({self.pending_draw} drawn)"
                self.pending_draw = 0
            self._advance()

        if ctype in WILDS:
            self.active_color = None
        elif color not in (None, "multi", "unknown"):
            self.active_color = color

        self.last_card = card
        return f"PLAY {color} {ctype} by {played_by}" + (f"  [{note}]" if note else "")

    def _check_draw(self) -> str | None:
        baseline = self._turn_start_counts.get(self.current)
        now = self._smoothed(self.current)
        if baseline is not None and now >= baseline + 1:
            drew = self.current
            if self.pending_draw:
                note = f"drew the accumulated {self.pending_draw} (plus_2 chain resolved)"
                self.pending_draw = 0
            else:
                note = "no legal play - drew 1"
            self._advance()
            return f"DRAW by {drew}  [{note}]"
        return None

    # ---------------------------------------------------- per-frame update

    def _believe(self, raw: dict[str, list[str]]) -> dict[str, list[str]]:
        """Fold a raw per-frame observation into the stable hand belief.

        The believed hand is the most frequent observation in the recent
        window (ties -> the most recent one), so a frame where an arm hides
        a row doesn't blank the state that surrounding frames agree on.
        """
        believed: dict[str, list[str]] = {}
        for p, cards in raw.items():
            self._hand_obs[p].append(tuple(cards))
            window = list(self._hand_obs[p])
            best = max(set(window), key=lambda t: (window.count(t),
                                                   max(i for i, w in enumerate(window) if w == t)))
            believed[p] = list(best)
        return believed

    def update(self, frame: dict) -> list[str]:
        dets = frame["detections"]
        self.draw_pile_present = any(d["cls"] == "upside" for d in dets)

        raw_hands, top = self._assign(dets)
        self.hands = self._believe(raw_hands)
        for p, cards in self.hands.items():
            self._count_hist[p].append(len(cards))

        fired: list[str] = []

        # ---- INIT: the start card must be colored; a wild start is the
        #      user's "illegal start card - draw and replace" scenario
        if self.phase in (Phase.SETUP, Phase.INIT):
            self.phase = Phase.INIT
            if top and top["type"] not in WILDS and top.get("color") not in (None, "multi", "unknown"):
                self.last_card = top
                self.active_color = top["color"]
                self._turn_start_counts[self.current] = self._smoothed(self.current)
                self.phase = Phase.PLAY
                fired.append(f"GAME START: colored card on discard ({top['color']} {top['type']})")
                self.events.extend(fired)
            elif top:
                fired.append(f"INIT: start card is a wild ({top['type']}) - "
                             "illegal start, waiting for a colored replacement")
            else:
                fired.append("INIT: no card seen on the discard spot yet")
            return fired

        # ---- PLAY: trigger A (discard top changed) with persistence
        if top is not None and top != self.last_card:
            needed = REVERT_PERSISTENCE if top == self._prev_card else TOP_PERSISTENCE
            if top == self._candidate:
                self._candidate_streak += 1
            else:
                self._candidate, self._candidate_streak = top, 1
            if self._candidate_streak >= needed:
                self._prev_card = self.last_card
                fired.append(self._apply_play(top))
                self._candidate, self._candidate_streak = None, 0
        else:
            self._candidate, self._candidate_streak = None, 0
            draw = self._check_draw()
            if draw:
                fired.append(draw)

        self.events.extend(fired)
        return fired

    # ------------------------------------------------------------- logging

    def frame_log(self, frame_name: str, fired: list[str]) -> str:
        hand = self.hands.get(self.current, [])
        lines = [
            f"frame: {frame_name}   phase: {self.phase.value}",
            f"players: {self.players}   turn order: {' -> '.join(self.turn_order)}",
            f"turn: {self.current}   direction: {self.direction}",
            f"discard: {self.last_card['color']} {self.last_card['type']}" if self.last_card else "discard: (not started)",
            f"active color: {self.active_color or 'undeclared (wild on top)'}",
            f"pending plus_2 draw: {self.pending_draw}   draw pile: "
            + ("present" if self.draw_pile_present else "not detected"),
            "hands:",
        ]
        for p in self.turn_order:
            cards = self.hands.get(p, [])
            marker = " <- turn" if p == self.current else ""
            lines.append(f"  {p} ({len(cards)}): {', '.join(cards) or '(none visible)'}{marker}")
        if fired:
            lines.append("events: " + "; ".join(fired))

        if self.phase is Phase.PLAY:
            players_cards = {p: len(cs) for p, cs in self.hands.items()}
            plays = legal_plays(hand, self.last_card, self.active_color, self.pending_draw)
            ranked = rank_plays(plays, hand, players_cards, self.active_color,
                                self.open_taki_color)
            lines.append("")
            if self.pending_draw and not plays:
                lines.append(f"RECOMMENDATION: draw {self.pending_draw} cards (no plus_2 - chain resolves)")
            elif not plays:
                lines.append("RECOMMENDATION: draw 1 card (no legal play)")
            else:
                best, why = ranked[0]
                lines.append(f"RECOMMENDATION: play {best}  ({why})")
                if len(hand) == 2:
                    lines.append('  -> this leaves ONE card: yell "one last card!"')
                for card, why in ranked[1:4]:
                    lines.append(f"  also legal: {card}  ({why})")
        return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Phased TAKI game engine with per-frame logs.")
    p.add_argument("--detections", default="outputs/detections_6229/detections.json",
                   help="per-frame detections JSON from main.py")
    p.add_argument("--out-dir", default="outputs/game_log")
    p.add_argument("--open-taki", action="store_true",
                   help="taki sequences are NOT closed ('closed taki' not announced)")
    p.add_argument("--players", type=int, default=None,
                   help="known player count - anchors seats only from frames "
                        "showing exactly this many well-formed hands")
    args = p.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    engine = GameEngine(frames, open_taki_closed=not args.open_taki,
                        expected_players=args.players)

    print(f"SETUP: {engine.players} players, turn order {' -> '.join(engine.turn_order)} "
          f"(first = top-most hand)")
    print(f"  draw pile anchored at {tuple(round(v) for v in engine.draw_anchor)}, "
          f"discard at {tuple(round(v) for v in engine.discard_anchor)}")
    for pl in engine.turn_order:
        n = engine.setup_counts[pl]
        r = engine._seat_radius[pl]
        warn = "" if n == EXPECTED_HAND_AT_START else f"  (expected {EXPECTED_HAND_AT_START} at game start)"
        print(f"  {pl}: {n} cards over the first {SETUP_WINDOW} frames, "
              f"hand area r={r:.0f}px{warn}")

    os.makedirs(args.out_dir, exist_ok=True)
    for fr in frames:
        fired = engine.update(fr)
        with open(os.path.join(args.out_dir, f"{fr['frame']}.txt"), "w") as f:
            f.write(engine.frame_log(fr["frame"], fired))

    print(f"\nwrote {len(frames)} frame logs -> {args.out_dir}/")
    print(f"events fired: {len(engine.events)}")
    for e in engine.events[:15]:
        print(f"  {e}")
    if len(engine.events) > 15:
        print(f"  ... and {len(engine.events) - 15} more")


if __name__ == "__main__":
    main()
