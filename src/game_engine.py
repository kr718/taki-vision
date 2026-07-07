"""TAKI game engine — the phased state machine that follows a whole game.

Flow (diagram: docs/game_flow.md, rules: docs/taki_rules.txt):

  SETUP  count close-together cards into hands (a hand is a horizontal or
         vertical row, ~8 cards at game start), locate the draw pile and the
         discard pile, order the seats clockwise, first player = top-most.
  INIT   wait until the discard top is a COLORED card (a wild has no color,
         so capture can't start on it).
  PLAY   steady-state loop: keep all counters (players, per-player cards and
         counts, direction, pending plus_2, current player), fire turn-end
         events, apply action-card effects, recommend legal plays, and write
         one annotated log per frame.

Turn-end triggers (either):
  A. the discard top changed            -> current player PLAYED that card
  B. current player's hand count +1     -> current player DREW (no legal play)

Effects on a play: stop skips one player; change_direction flips CW/CCW;
plus keeps the same player; plus_2 accumulates the pending draw (next player
answers with plus_2 or draws the total); an unclosed open_taki keeps the turn
while same-color cards land. If detection fails on a frame the state is
preserved and re-tried on the next frame.

    python src/game_engine.py --detections outputs/detections_6229/detections.json

Outputs one frame_XXXXX.txt per frame to --out-dir (default outputs/game_log),
in the same format annotate_video.py --recommendations overlays on the video.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game_state import discard_top, split_hands_and_discard
from src.recommend import WILDS, legal_plays, rank_plays, split_card
from src.state_parser import anchor_seats, assign_hands

EXPECTED_HAND_AT_START = 8   # rules section 1 (soft check - warns, not fatal)
SMOOTH_WINDOW = 5            # frames of median smoothing on hand counts
TOP_PERSISTENCE = 2          # frames a new discard top must persist
REVERT_PERSISTENCE = 8       # frames for a reversion (A->B->A pile flicker)


class Phase(Enum):
    SETUP = "SETUP"
    INIT = "INIT"
    PLAY = "PLAY"


class GameEngine:
    """Holds the full game state and advances it one frame at a time."""

    # ------------------------------------------------------------- SETUP

    def __init__(self, frames: list[dict], open_taki_closed: bool = True,
                 expected_players: int | None = None):
        self.phase = Phase.SETUP
        self.frames = frames
        self.open_taki_closed = open_taki_closed

        # 1-2. players + their cards: seats anchored from well-segmented
        # frames. A hand is 3..10 cards (setup deals 8; the played-cards
        # history row and mid-play singletons are excluded from anchoring).
        self.seats = anchor_seats(frames, expected=expected_players,
                                  min_hand=3, max_hand=10)
        if not self.seats:
            raise SystemExit("SETUP failed: no player hands found in the video")
        self.players = len(self.seats)

        # 6. first player = the TOP-MOST hand in the frame (smallest y)
        top_seat = min(self.seats, key=lambda s: s["anchor"][1])
        # 7. turn order ring: seats are already ordered by angle around the
        #    table (image coords, y down -> increasing angle = clockwise);
        #    rotate the ring so it starts at the top player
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

        # smoothing / persistence state
        self._count_hist: dict[str, deque] = {p: deque(maxlen=SMOOTH_WINDOW)
                                              for p in self.turn_order}
        self._turn_start_counts: dict[str, int] = {}
        self._candidate: dict | None = None
        self._candidate_streak = 0
        self.events: list[str] = []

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
        if not hist:
            return 0
        return sorted(hist)[len(hist) // 2]

    # -------------------------------------------------------- PLAY events

    def _apply_play(self, card: dict) -> str:
        """Trigger A: the discard top changed -> current player played."""
        color, ctype = card.get("color"), card["type"]
        played_by = self.current
        note = ""

        # continuation of an unclosed taki: same color keeps the turn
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

        # active color: wilds leave it unknown until the next colored card
        if ctype in WILDS:
            self.active_color = None
        elif color not in (None, "multi", "unknown"):
            self.active_color = color

        self.last_card = card
        return f"PLAY {color} {ctype} by {played_by}" + (f"  [{note}]" if note else "")

    def _check_draw(self) -> str | None:
        """Trigger B: current player's smoothed hand count went up by one."""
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

    def update(self, frame: dict) -> list[str]:
        """Advance the engine one frame; returns the events that fired."""
        dets = frame["detections"]
        _, discard, upside = split_hands_and_discard(dets)
        self.draw_pile_present = upside is not None

        self.hands = assign_hands(dets, self.seats)
        for p, cards in self.hands.items():
            self._count_hist[p].append(len(cards))

        fired: list[str] = []
        top = discard_top(discard)

        # ---- INIT: wait for a colored card on the discard pile
        if self.phase in (Phase.SETUP, Phase.INIT):
            self.phase = Phase.INIT
            if top and top["type"] not in WILDS and top.get("color") not in (None, "multi", "unknown"):
                self.last_card = top
                self.active_color = top["color"]
                self._turn_start_counts[self.current] = self._smoothed(self.current)
                self.phase = Phase.PLAY
                fired.append(f"GAME START: colored card on discard ({top['color']} {top['type']})")
                self.events.extend(fired)
            else:
                fired.append("INIT: waiting for a colored card on the discard pile")
            return fired

        # ---- PLAY: trigger A (discard top changed), persistence-filtered
        if top is not None and top != self.last_card:
            needed = REVERT_PERSISTENCE if self._candidate_streak == 0 and top == getattr(self, "_prev_card", None) else TOP_PERSISTENCE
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
            # ---- trigger B (a draw) only checked when no play is pending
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

    # SETUP report
    sizes = {p: len(assign_hands(frames[0]["detections"], engine.seats).get(p, []))
             for p in engine.turn_order}
    print(f"SETUP: {engine.players} players, turn order {' -> '.join(engine.turn_order)} "
          f"(first = top-most hand)")
    for pl, n in sizes.items():
        warn = "" if n == EXPECTED_HAND_AT_START else f"  (expected {EXPECTED_HAND_AT_START} at game start)"
        print(f"  {pl}: {n} cards at first frame{warn}")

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
