"""THE ARBITER. Small, and reads like the game (docs/AI_prompt2.txt Part 4).

arbitrate() is the ONLY place where noisy evidence becomes a committed event.
The turn is an EXPLICIT state machine (Part 5 idea #3):

    AWAITING_PLAY(player)   -- normal turn: waiting for a play or a draw
    DRAWING(player, n)      -- a multi-card draw holds the whole game

plus the taki sequence state, which lives in rules.GameState because it is a
rules concept, not an evidence concept. Every gate (persistence counters,
turn baseline, response bias, forced draws, hold exits) is here and nowhere
else - "the turn is jumpy" always maps to this one file.

    python -m src.taki.engine --detections outputs/detections_6249.json --players 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.taki import layout as L
from src.taki import perception as P
from src.taki import rules as R

TOP_PERSISTENCE = 2       # frames a new discard top must persist
RELATIVE_PERSISTENCE = 6  # frames when the current player only holds a
                          # RELATIVE of the read (likely a pile misread:
                          # the true reading, exact in the hand, needs just
                          # TOP_PERSISTENCE and wins the race)
UNOWNED_PERSISTENCE = 16  # frames when NOTHING in the hand could be the
                          # read - near-certain misclassification
REVERT_PERSISTENCE = 8    # frames for an A->B->A pile reversion
MIN_EVENT_GAP = 2         # frames between committed events: two plays can
                          # never happen one frame apart in a real game
PLAY_HOLD_MAX = 8         # frames waiting for card-movement evidence
DRAW_PERSISTENCE = 4      # frames a +1 count must persist to be a draw
VANISH_PERSISTENCE = 4    # frames a -1 count must persist for an identical-
                          # card play (deck has two copies of every card:
                          # playing a blue_3 ONTO a blue_3 never changes the
                          # top name, so the evidence is the card leaving
                          # the current player's hand area)
RESPONSE_BIAS = 5         # x longer draw evidence when a plus_2 answer is held
DRAW_TIMEOUT = 48         # frames before a multi-draw hold gives up
UNKNOWN_STABLE = 3        # observations before an unknown gets an identity


class Turn(Enum):
    AWAITING_PLAY = "awaiting play"
    DRAWING = "drawing"


class GameEngine:
    def __init__(self, frames: list[dict], players: int | None = None):
        self.layout = L.build_layout(frames, expected_players=players)
        self.belief = P.Belief(self.layout.turn_order)
        self.reg_frame, start_hands, reg_warn = L.register(frames, self.layout, P.observe)
        self.warnings = self.layout.warnings + reg_warn

        self.state = R.GameState(turn_order=self.layout.turn_order, hands=start_hands)
        self.turn = Turn.AWAITING_PLAY
        self.started = False          # becomes True on the first COLORED top
        self.frame_idx = -1
        self.events: list[str] = []

        # evidence gates (all of them, in one place)
        self._candidate: str | None = None
        self._streak = 0
        self._prev_top: str | None = None
        self._play_hold = 0
        self._draw_streak = 0
        self._vanish_streak = 0
        self._turn_baseline: int | None = None
        self._last_commit_idx = -MIN_EVENT_GAP  # frame of the last committed event
        self._drawing: tuple[str, int, int, int] | None = None  # player, target, owed, deadline

    # ------------------------------------------------------------ stepping

    def step(self, frame: dict) -> list[str]:
        self.frame_idx += 1
        obs = P.observe(frame["detections"], self.layout)
        stable = self.belief.fold(obs)
        self.draw_pile_seen = obs.draw_pile_seen
        self.observed = stable

        fired: list[str] = []
        if self.frame_idx < self.reg_frame:
            return ["SETUP: registering players (waiting for the all-8 window)"]
        if self.frame_idx == self.reg_frame:
            fired.append(f"REGISTERED {len(self.state.turn_order)} players with "
                         f"{R.STARTING_HAND} cards each")
        if not self.started:
            fired += self._init_gate(obs)
            self.events += [f for f in fired if "GAME START" in f or "REGISTERED" in f]
            return fired

        fired += self._resolve_unknowns()
        fired += self.arbitrate(obs)
        self.events += fired
        return fired

    def _init_gate(self, obs: P.Observation) -> list[str]:
        """INIT: the game starts only on a COLORED discard top."""
        top = obs.pile_top
        if top is None:
            return ["INIT: no card seen on the discard spot yet"]
        color, ctype = R.split_card(top)
        if ctype in R.WILDS or color in (None, "multi", "unknown"):
            return [f"INIT: start card is a wild ({ctype}) - illegal start, "
                    f"waiting for a colored replacement"]
        self.state.top = top
        self.state.active_color = color
        self.started = True
        return [f"GAME START: colored card on discard ({top})"]

    # ----------------------------------------------------------- arbiter

    def arbitrate(self, obs: P.Observation) -> list[str]:
        """Noisy evidence -> committed events. The only trust boundary."""
        s = self.state
        fired: list[str] = []
        # no two committed events within MIN_EVENT_GAP frames: evidence keeps
        # accruing below, but commits wait - a real game cannot produce two
        # plays one frame apart
        gap_ok = self.frame_idx - self._last_commit_idx >= MIN_EVENT_GAP

        # === state: DRAWING - the hold blocks everything, with 3 exits ===
        if self.turn is Turn.DRAWING:
            player, target, owed, deadline = self._drawing
            done = self.belief.count(player) >= target
            played = self._top_change_confirmed(obs)
            if done or played or self.frame_idx >= deadline:
                gained = self._identify_gained(player, owed)
                fired += [f"DRAW finished by {player} (+{', '.join(gained)})"]
                fired += R.apply_draw(s, player, gained, chain=True)
                self.belief.flush()      # in-motion garbage must not linger
                self._reset_turn_gates()
                self.turn = Turn.AWAITING_PLAY
                self._drawing = None
                self._last_commit_idx = self.frame_idx
                if played:                # the next play is already here
                    fired += [f"PLAY {obs.pile_top} (closed the draw)"]
                    fired += R.apply_play(s, obs.pile_top)
                    self._reset_top_gates()
            return fired

        # === state: AWAITING_PLAY ===
        # rules-driven forced draw: chain pending + no answer in hand
        if R.must_draw_chain(s) and gap_ok:
            n = s.pending_draw
            s.pending_draw = 0
            target = len(s.hands[s.current]) + n
            self._drawing = (s.current, target, n, self.frame_idx + DRAW_TIMEOUT)
            self.turn = Turn.DRAWING
            self._last_commit_idx = self.frame_idx
            return [f"DRAW started by {s.current}: no plus_2 to answer - "
                    f"must draw {n} (turn held)"]

        # trigger A: the discard top changed (a play)
        if self._top_change_confirmed(obs) and gap_ok:
            top = obs.pile_top
            moved = (self.belief.latest_count(s.current) < len(s.hands[s.current])
                     or self.belief.count(s.current) < len(s.hands[s.current])
                     or top in s.hands[s.current])
            if moved or self._play_hold >= PLAY_HOLD_MAX:
                if not moved:
                    fired.append(f"WARNING: play accepted without hand-count "
                                 f"evidence after {PLAY_HOLD_MAX} frames")
                fired.append(f"PLAY {top} by {s.current}")
                fired += R.apply_play(s, top)
                self._reset_top_gates()
                self._reset_turn_gates()
                self._last_commit_idx = self.frame_idx
            else:
                self._play_hold += 1
            return fired

        # trigger A2: IDENTICAL-CARD PLAY - the current player holds a copy
        # of the exact top card and played it: the top name never changes,
        # so the evidence is that specific card leaving their hand area
        if self._identical_play_confirmed() and gap_ok:
            top = s.top
            fired.append(f"PLAY {top} by {s.current} (identical card - top unchanged)")
            fired += R.apply_play(s, top)
            self._reset_top_gates()
            self._reset_turn_gates()
            self._last_commit_idx = self.frame_idx
            return fired

        # trigger B: the current player's count rose DURING their turn
        draw = self._draw_confirmed()
        if draw and gap_ok:
            if s.pending_draw:   # chain resolved by choice-draw
                n = s.pending_draw
                s.pending_draw = 0
                target = len(s.hands[s.current]) + n
                self._drawing = (s.current, target, n, self.frame_idx + DRAW_TIMEOUT)
                self.turn = Turn.DRAWING
                self._last_commit_idx = self.frame_idx
                return [f"DRAW started by {s.current}: drawing the accumulated {n} (turn held)"]
            gained = self._identify_gained(s.current, 1)
            fired.append(f"DRAW by {s.current} (+{gained[0]})")
            fired += R.apply_draw(s, s.current, gained, chain=False)
            self._reset_turn_gates()
            self._last_commit_idx = self.frame_idx
        return fired

    # ------------------------------------------------------------- gates

    def _top_change_confirmed(self, obs: P.Observation) -> bool:
        top = obs.pile_top
        if top is None or top == self.state.top:
            self._candidate, self._streak = None, 0
            return False
        if top == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = top, 1
            self._play_hold = 0
        # PROVENANCE GATE: the discard may only change to a card that came
        # from the current player's hand. A read the player owns exactly
        # commits fast; a relative-only read (probable misclassification -
        # e.g. a green_8 flickering as green_5) must out-persist the true
        # reading; a read nobody could have played is held near-forever.
        own = R.ownership(self.state.hands[self.state.current], top)
        needed = TOP_PERSISTENCE
        if own == "relative":
            needed = RELATIVE_PERSISTENCE
        elif own == "none":
            needed = UNOWNED_PERSISTENCE
        if top == self._prev_top:
            needed = max(needed, REVERT_PERSISTENCE)
        return self._streak >= needed

    def _identical_play_confirmed(self) -> bool:
        """The current player holds a copy of the exact top card, and for
        VANISH_PERSISTENCE frames their hand reads exactly one card short
        with THAT card being the one missing. Requiring the specific card
        (not just a count drop) keeps arm-occlusion from faking a play."""
        s = self.state
        hand = s.hands[s.current]
        if s.top is None or s.top not in hand:
            self._vanish_streak = 0
            return False
        latest = self.belief.latest(s.current)
        one_short = len(latest) == len(hand) - 1
        top_missing = s.top in (Counter(hand) - Counter(latest))
        if one_short and top_missing:
            self._vanish_streak += 1
        else:
            self._vanish_streak = 0
        return (self._vanish_streak >= VANISH_PERSISTENCE
                and self.belief.count(s.current) <= len(hand) - 1)

    def _draw_confirmed(self) -> bool:
        s = self.state
        if self._turn_baseline is None:
            if len(self.belief.window[s.current]) >= P.BELIEF_WINDOW:
                # tracked count is the floor: a dip at turn start must not
                # make the normal count look like a draw
                self._turn_baseline = max(self.belief.count(s.current),
                                          len(s.hands[s.current]))
            return False
        if self.belief.latest_count(s.current) >= self._turn_baseline + 1:
            self._draw_streak += 1
        else:
            self._draw_streak = 0
        needed = DRAW_PERSISTENCE
        if s.pending_draw and any(R.split_card(c)[1] == "plus_2"
                                  for c in s.hands[s.current]):
            needed *= RESPONSE_BIAS   # they hold an answer - expect the play
        return (self._draw_streak >= needed
                and self.belief.count(s.current) >= self._turn_baseline + 1)

    def _identify_gained(self, player: str, n: int) -> list[str]:
        obs = Counter(self.belief.latest(player))
        new = list((obs - Counter(self.state.hands[player])).elements())
        return new[:n] + [R.UNKNOWN] * max(0, n - len(new))

    def _resolve_unknowns(self) -> list[str]:
        """Name unknown_card placeholders from stable observations."""
        fired = []
        for p in self.state.turn_order:
            hand = self.state.hands[p]
            if R.UNKNOWN not in hand:
                continue
            window = list(self.belief.window[p])
            if len(window) < UNKNOWN_STABLE:
                continue
            known = Counter(c for c in hand if c != R.UNKNOWN)
            for cand in set(window[-1]):
                extra_now = Counter(window[-1]) - known
                if cand in extra_now and sum(
                        1 for o in window if cand in (Counter(o) - known)) >= UNKNOWN_STABLE:
                    hand.remove(R.UNKNOWN)
                    hand.append(cand)
                    hand.sort()
                    fired.append(f"(resolved an unknown card in {p}'s hand as {cand})")
                    break
        return fired

    def _reset_top_gates(self):
        self._prev_top = self.state.top
        self._candidate, self._streak, self._play_hold = None, 0, 0

    def _reset_turn_gates(self):
        self._draw_streak = 0
        self._vanish_streak = 0
        self._turn_baseline = None

    # ------------------------------------------------------------ logging

    def frame_log(self, frame_name: str, fired: list[str]) -> str:
        s = self.state
        phase = "SETUP" if self.frame_idx < self.reg_frame else \
                ("INIT" if not self.started else "PLAY")
        lines = [
            f"frame: {frame_name}   phase: {phase}   turn-state: {self.turn.value}",
            f"players: {len(s.turn_order)}   turn order: {' -> '.join(s.turn_order)}",
            f"turn: {s.current}   direction: {s.direction}",
            f"discard: {s.top or '(not started)'}   active color: "
            f"{s.active_color or 'undeclared'}",
            f"pending plus_2 draw: {s.pending_draw}   draw pile: "
            + ("present" if getattr(self, 'draw_pile_seen', True) else "not detected"),
            f"taki: {s.taki_color or ('pending color' if s.super_taki_pending else 'no')}",
            "hands (tracked):",
        ]
        for p in s.turn_order:
            cards = s.hands[p]
            seen = self.belief.count(p)
            drift = f"  [seen: {seen}]" if self.started and seen != len(cards) else ""
            mark = " <- turn" if p == s.current else ""
            lines.append(f"  {p} ({len(cards)}): {', '.join(cards) or '(empty)'}{drift}{mark}")
        if self.started:
            favs, n = R.favorite_to_win(s.hands)
            if n == 0:
                lines.append(f"WINNER: {favs[0]}")
            elif len(favs) == 1:
                lines.append(f"favorite to win: {favs[0]} ({n} cards left)")
            else:
                lines.append(f"favorite to win: tie - {', '.join(favs)} ({n} cards each)")
        if self.turn is Turn.DRAWING and self._drawing:
            player, _, owed, _ = self._drawing
            lines.append(f">> {player} IS DRAWING {owed} CARDS - turn held <<")
        if fired:
            lines.append("events: " + "; ".join(fired))
        if self.started and self.turn is Turn.AWAITING_PLAY:
            ranked = R.recommend(s)
            best, why = ranked[0]
            lines.append("")
            lines.append(f"RECOMMENDATION: {'draw' if best == 'draw' else 'play ' + best}  ({why})")
            for card, why in ranked[1:4]:
                lines.append(f"  also legal: {card}  ({why})")
        return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="TAKI engine v2 (clean architecture)")
    ap.add_argument("--detections", required=True)
    ap.add_argument("--out-dir", default="outputs/game_log_v2")
    ap.add_argument("--players", type=int, default=None)
    args = ap.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    eng = GameEngine(frames, players=args.players)
    print(f"LAYOUT: {len(eng.layout.turn_order)} players, "
          f"turn order {' -> '.join(eng.layout.turn_order)}")
    print(f"  draw {tuple(round(v) for v in eng.layout.draw_anchor)}, "
          f"discard {tuple(round(v) for v in eng.layout.discard_anchor)}, "
          f"registration frame {eng.reg_frame}")
    for w in eng.warnings:
        print(f"  WARNING: {w}")

    os.makedirs(args.out_dir, exist_ok=True)
    for fr in frames:
        fired = eng.step(fr)
        with open(os.path.join(args.out_dir, f"{fr['frame']}.txt"), "w") as f:
            f.write(eng.frame_log(fr["frame"], fired))

    warn = sum(1 for e in eng.events if "WARNING" in e)
    print(f"\n{len(frames)} frames -> {len(eng.events)} events ({warn} warnings)")
    for e in eng.events[:22]:
        print(f"  {e}")
    if len(eng.events) > 22:
        print(f"  ... and {len(eng.events) - 22} more")


if __name__ == "__main__":
    main()
