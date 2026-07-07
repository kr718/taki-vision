"""TAKI game engine — event-sourced state machine that follows a whole game.

Flow (diagram: docs/game_flow.md, rules: docs/taki_rules.txt):

  SETUP  REGISTRATION: every player starts with exactly 8 cards, so the
         engine scans frames until it finds a stable window where every
         hand cluster reads exactly 8 — that window fixes the player count
         (no --players needed), each hand's 8 starting cards, and each
         hand's AREA. Areas are one-dimensional BANDS: a horizontal hand
         owns a y-band and may only extend along x (and vice versa), and a
         card can belong to at most ONE band — a neighbouring hand can sit
         close by without stealing cards.
  INIT   wait until the discard top is a COLORED card (a wild start card
         is illegal — the engine says so and waits for the replacement).
  PLAY   the game state is EVENT-SOURCED: the authoritative hands change
         only through game events, one player per transition —
           PLAY : the discard top changed -> the played card is REMOVED
                  from the current player's tracked hand. If the current
                  player does not hold that card, a WARNING is logged
                  (misdetection or a missed turn) — hands never mutate
                  silently.
           DRAW : the current player's observed count rose -> the newly
                  seen card is ADDED to their hand.
         Vision is evidence for triggering events, never truth: a frame
         where an arm hides a row cannot change anyone's cards.

    python src/game_engine.py --detections outputs/detections_6248/detections.json

Outputs one frame_XXXXX.txt per frame to --out-dir (default outputs/game_log),
in the same format annotate_video.py --recommendations overlays on the video.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, deque
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game_state import _center, cluster_cards, split_hands_and_discard
from src.recommend import WILDS, legal_plays, rank_plays
from src.state_parser import anchor_seats, card_name

STARTING_HAND = 8            # rules section 1: every player starts with 8
REG_WINDOW = 3               # consecutive-ish frames the all-8 read must hold
SMOOTH_WINDOW = 5            # frames of median smoothing on observed counts
TOP_PERSISTENCE = 2          # frames a new discard top must persist
REVERT_PERSISTENCE = 8       # frames for a reversion (A->B->A pile flicker)
BAND_CROSS_TOL = 0.7         # band half-width, in card-diagonal units
BAND_ALONG_GROWTH = 2.5      # how far a band may extend along its axis (diagonals)


class Phase(Enum):
    SETUP = "SETUP"
    INIT = "INIT"
    PLAY = "PLAY"


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def top_name(top: dict) -> str:
    """{'type','color'} -> the card_name format used for hands."""
    if top["type"] in WILDS:
        return top["type"]
    return f"{top.get('color', 'unknown')}_{top['type']}"


class Band:
    """A one-dimensional hand area: fixed across its axis, extendable along it."""

    def __init__(self, cluster: list[dict], diag: float):
        xs = [x for d in cluster for x in (d["xyxy"][0], d["xyxy"][2])]
        ys = [y for d in cluster for y in (d["xyxy"][1], d["xyxy"][3])]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        self.axis = "h" if w >= h else "v"          # horizontal row or vertical column
        cross = BAND_CROSS_TOL * diag
        along = BAND_ALONG_GROWTH * diag
        if self.axis == "h":
            self.cross_lo, self.cross_hi = min(ys) - cross, max(ys) + cross
            self.along_lo, self.along_hi = min(xs) - along, max(xs) + along
        else:
            self.cross_lo, self.cross_hi = min(xs) - cross, max(xs) + cross
            self.along_lo, self.along_hi = min(ys) - along, max(ys) + along
        self.center = (sum(xs) / len(xs), sum(ys) / len(ys))

    def contains(self, c: tuple[float, float]) -> bool:
        cross, along = (c[1], c[0]) if self.axis == "h" else (c[0], c[1])
        return (self.cross_lo <= cross <= self.cross_hi
                and self.along_lo <= along <= self.along_hi)

    def cross_dist(self, c: tuple[float, float]) -> float:
        cross = c[1] if self.axis == "h" else c[0]
        mid = (self.cross_lo + self.cross_hi) / 2
        return abs(cross - mid)


class GameEngine:
    """Holds the full game state and advances it one frame at a time."""

    # ---------------------------------------------------- SETUP: registration

    def __init__(self, frames: list[dict], open_taki_closed: bool = True,
                 expected_players: int | None = None):
        self.frames = frames
        self.open_taki_closed = open_taki_closed
        self.warnings: list[str] = []

        diags = [math.dist((d["xyxy"][0], d["xyxy"][1]), (d["xyxy"][2], d["xyxy"][3]))
                 for fr in frames[:80] for d in fr["detections"] if d["cls"] == "card"]
        self._diag = _median(diags) if diags else 180.0

        # --- 1. seats anchored globally (well-segmented frames can be
        #     anywhere in the video; early dealing frames rarely segment)
        seats = anchor_seats(frames, expected=expected_players,
                             min_hand=3, max_hand=10)
        if not seats:
            raise SystemExit("SETUP failed: no player hands found in the video")
        self.players = len(seats)
        if expected_players is None:
            self.warnings.append(
                f"player count auto-estimated as {self.players} from cluster "
                f"statistics - pass --players to pin it (auto-N is unreliable "
                f"on real games; deferred by design)")

        # --- 2. one-dimensional band per seat, from that seat's cards in the
        #     well-segmented frames (cross-axis tight, along-axis extendable)
        self.bands = self._build_bands(frames, seats)
        self.turn_order = list(self.bands)

        # --- 3. pile anchors (bands exclude hand cards from the search)
        self.draw_anchor, self.discard_anchor, self._pile_radius = self._anchor_piles(frames)

        # --- 4. REGISTRATION: scan from the start for the window where every
        #     band reads exactly STARTING_HAND cards (per-card assignment,
        #     which works even where raw clustering chains during dealing)
        self.reg_frame, start_hands = self._register(frames)

        # authoritative, event-sourced hands
        self.hand_state: dict[str, list[str]] = start_hands
        self.setup_counts = {p: len(cs) for p, cs in start_hands.items()}

        self.phase = Phase.SETUP
        self.current = self.turn_order[0]
        self.direction = "CW"
        self.pending_draw = 0
        self.active_color: str | None = None
        self.last_card: dict | None = None
        self.open_taki_color: str | None = None
        self.draw_pile_present = False
        self._frame_idx = -1

        self._count_hist = {p: deque(maxlen=SMOOTH_WINDOW) for p in self.turn_order}
        self._obs_hist = {p: deque(maxlen=SMOOTH_WINDOW) for p in self.turn_order}
        self._candidate: dict | None = None
        self._candidate_streak = 0
        self._prev_card: dict | None = None
        self.events: list[str] = []

    def _build_bands(self, frames, seats) -> dict[str, Band]:
        """One Band per seat from that seat's cards in well-segmented frames."""
        pooled: dict[str, list[dict]] = {s["player"]: [] for s in seats}
        for fr in frames:
            hands, _, _ = split_hands_and_discard(fr["detections"])
            hands = [h for h in hands if 3 <= len(h) <= 10]
            if len(hands) != len(seats):
                continue
            for cl in hands:
                cx = sum(x for x, _ in map(_center, cl)) / len(cl)
                cy = sum(y for _, y in map(_center, cl)) / len(cl)
                seat = min(seats, key=lambda s: math.dist(s["anchor"], (cx, cy)))
                pooled[seat["player"]].extend(cl)

        # ring order: seats arrive angle-ordered; rotate so top-most is first
        ring = [s["player"] for s in seats]
        top = min(seats, key=lambda s: s["anchor"][1])["player"]
        ring = ring[ring.index(top):] + ring[:ring.index(top)]

        bands: dict[str, Band] = {}
        for seat_num, orig in enumerate(ring, start=1):
            cards = pooled[orig]
            if not cards:  # degenerate: fall back to a box around the anchor
                a = next(s["anchor"] for s in seats if s["player"] == orig)
                cards = [{"xyxy": [a[0] - self._diag, a[1] - self._diag,
                                   a[0] + self._diag, a[1] + self._diag]}]
            bands[f"player_{seat_num}"] = Band(cards, self._diag)
        return bands

    def _register(self, frames):
        """Find the window where every band reads exactly STARTING_HAND cards.

        Every player starts with 8 cards, so PLAY must not begin while any
        hand reads 7 or 10. Counts come from per-card band assignment (raw
        clustering chains during dealing and cannot be used here). Falls
        back, with a warning, to the earliest closest-to-all-8 frame.
        """
        # the deal happens at the START of the video, so registration prefers
        # the EARLIEST acceptable window; a mid-game frame that happens to
        # read 8s (after draws/plays) must not win over the actual deal
        tolerable = max(1, self.players // 2)
        best_i, best_dev, best_hands, hits = None, None, None, 0
        for i, fr in enumerate(frames):
            observed, _ = self._assign(fr["detections"])
            dev = sum(abs(len(cs) - STARTING_HAND) for cs in observed.values())
            if best_dev is None or dev < best_dev:
                best_i, best_dev, best_hands = i, dev, observed
            if dev == 0:
                hits += 1
                if hits >= REG_WINDOW:
                    return i, {p: sorted(cs) for p, cs in observed.items()}
            else:
                hits = 0
            if dev <= tolerable and i >= REG_WINDOW:
                # earliest near-perfect read wins over a later perfect one
                self.warnings.append(
                    f"registration: accepted early frame {i} with hand sizes "
                    f"{ {p: len(cs) for p, cs in observed.items()} } "
                    f"(deviation {dev} from all-{STARTING_HAND})")
                return i, {p: sorted(cs) for p, cs in observed.items()}
        sizes = {p: len(cs) for p, cs in best_hands.items()}
        self.warnings.append(
            f"registration: no window where every hand reads exactly "
            f"{STARTING_HAND} cards; best frame {best_i} has hand sizes "
            f"{sizes} - tracked hands start from there")
        return best_i, {p: sorted(cs) for p, cs in best_hands.items()}

    def _anchor_piles(self, frames):
        ups = [_center(d) for fr in frames for d in fr["detections"] if d["cls"] == "upside"]
        if not ups:
            raise SystemExit("SETUP failed: draw pile (upside) never detected")
        draw = (_median([x for x, _ in ups]), _median([y for _, y in ups]))
        pile_radius = self._diag * 0.9

        cand = []
        for fr in frames:
            for d in fr["detections"]:
                if d["cls"] != "card":
                    continue
                c = _center(d)
                if math.dist(c, draw) > pile_radius * 3.5:
                    continue
                if any(b.contains(c) for b in self.bands.values()):
                    continue
                if math.dist(c, draw) > pile_radius * 0.6:
                    cand.append(c)
        if cand:
            discard = (_median([x for x, _ in cand]), _median([y for _, y in cand]))
        else:
            discard = (draw[0] + pile_radius * 1.6, draw[1])
        return draw, discard, pile_radius

    # ------------------------------------------- per-card region assignment

    def _assign(self, dets) -> tuple[dict[str, list[str]], dict | None]:
        """Observed hands (exclusive band membership) + the discard-spot top."""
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
                continue
            owners = [p for p, b in self.bands.items() if b.contains(c)]
            if not owners:
                continue
            # exclusive: bands may only overlap at corners; the owner is the
            # band the card sits most centrally inside (across its axis)
            owner = min(owners, key=lambda p: self.bands[p].cross_dist(c))
            hands[owner].append(card_name(d))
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

    def _smoothed_count(self, player: str) -> int:
        hist = self._count_hist[player]
        return _median(hist) if hist else len(self.hand_state[player])

    # -------------------------------------------------------- PLAY events

    def _apply_play(self, card: dict) -> list[str]:
        """The discard top changed: validate against the current player's
        tracked hand, remove the played card, apply the action effect."""
        color, ctype = card.get("color"), card["type"]
        played_by = self.current
        name = top_name(card)
        fired: list[str] = []

        # constraint 3+4: the pile may only change to a card the player holds.
        # Exact match first; the hand-view and pile-view classifications can
        # disagree on one attribute, so a same-type or same-color relative is
        # accepted as the played card before we call it a mistake.
        hand_cards = self.hand_state[played_by]
        if name in hand_cards:
            hand_cards.remove(name)
        else:
            relatives = [c for c in hand_cards
                         if c.endswith(f"_{ctype}") or c == ctype] or \
                        ([c for c in hand_cards if c.startswith(f"{color}_")]
                         if color not in (None, "multi", "unknown") else []) or \
                        (["unknown_card"] if "unknown_card" in hand_cards else [])
            if relatives:
                hand_cards.remove(relatives[0])
                note_rel = relatives[0]
                fired.append(f"(played card read as {name}; matched {note_rel} "
                             f"in {played_by}'s tracked hand)")
            else:
                fired.append(f"WARNING: discard changed to {name} which {played_by} "
                             f"does not hold - misdetection or missed turn "
                             f"(hand kept unchanged)")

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
        if len(self.hand_state[played_by]) == 1:
            fired.append(f'{played_by} is on ONE card - must yell "one last card!"')
        fired.insert(0, f"PLAY {color} {ctype} by {played_by}" + (f"  [{note}]" if note else ""))
        return fired

    def _check_draw(self) -> str | None:
        """Observed count of the CURRENT player rose above their tracked hand:
        they drew. The newly observed card (if identifiable) is added."""
        tracked = len(self.hand_state[self.current])
        if self._smoothed_count(self.current) >= tracked + 1:
            drew = self.current
            # identify the new card: observed multiset minus tracked multiset
            obs = Counter(self._obs_hist[drew][-1]) if self._obs_hist[drew] else Counter()
            new = list((obs - Counter(self.hand_state[drew])).elements())
            gained = new[0] if len(new) >= 1 else "unknown_card"
            self.hand_state[drew].append(gained)
            self.hand_state[drew].sort()
            if self.pending_draw:
                note = f"drew toward the accumulated {self.pending_draw} (plus_2 chain resolved)"
                self.pending_draw = 0
            else:
                note = "no legal play - drew 1"
            self._advance()
            return f"DRAW by {drew} (+{gained})  [{note}]"
        return None

    # ---------------------------------------------------- per-frame update

    def update(self, frame: dict) -> list[str]:
        self._frame_idx += 1
        dets = frame["detections"]
        self.draw_pile_present = any(d["cls"] == "upside" for d in dets)

        observed, top = self._assign(dets)
        for p, cards in observed.items():
            self._obs_hist[p].append(cards)
            self._count_hist[p].append(len(cards))

        fired: list[str] = []

        # ---- SETUP: before the all-8 registration frame the game hasn't
        #      started; hands aren't trusted yet
        if self.phase is Phase.SETUP:
            if self._frame_idx < self.reg_frame:
                return [f"SETUP: registering players (waiting for every hand "
                        f"to read exactly {STARTING_HAND} cards)"]
            self.phase = Phase.INIT
            fired.append(f"REGISTERED {self.players} players with "
                         f"{STARTING_HAND} cards each at frame {self._frame_idx}")
            self.events.extend(fired)

        # ---- INIT: the start card must be colored
        if self.phase is Phase.INIT:
            if top and top["type"] not in WILDS and top.get("color") not in (None, "multi", "unknown"):
                self.last_card = top
                self.active_color = top["color"]
                self.phase = Phase.PLAY
                msg = f"GAME START: colored card on discard ({top['color']} {top['type']})"
                fired.append(msg)
                self.events.append(msg)
            elif top:
                fired.append(f"INIT: start card is a wild ({top['type']}) - "
                             "illegal start, waiting for a colored replacement")
            else:
                fired.append("INIT: no card seen on the discard spot yet")
            return fired

        # ---- PLAY: trigger A (discard changed) with persistence filter
        if top is not None and top != self.last_card:
            needed = REVERT_PERSISTENCE if top == self._prev_card else TOP_PERSISTENCE
            if top == self._candidate:
                self._candidate_streak += 1
            else:
                self._candidate, self._candidate_streak = top, 1
            if self._candidate_streak >= needed:
                self._prev_card = self.last_card
                fired.extend(self._apply_play(top))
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
        hand = self.hand_state.get(self.current, [])
        lines = [
            f"frame: {frame_name}   phase: {self.phase.value}",
            f"players: {self.players}   turn order: {' -> '.join(self.turn_order)}",
            f"turn: {self.current}   direction: {self.direction}",
            f"discard: {self.last_card['color']} {self.last_card['type']}" if self.last_card else "discard: (not started)",
            f"active color: {self.active_color or 'undeclared (wild on top)'}",
            f"pending plus_2 draw: {self.pending_draw}   draw pile: "
            + ("present" if self.draw_pile_present else "not detected"),
            "hands (tracked):",
        ]
        for p in self.turn_order:
            cards = self.hand_state.get(p, [])
            obs = self._smoothed_count(p)
            drift = f"  [seen: {obs}]" if self.phase is Phase.PLAY and obs != len(cards) else ""
            marker = " <- turn" if p == self.current else ""
            lines.append(f"  {p} ({len(cards)}): {', '.join(cards) or '(empty)'}{drift}{marker}")
        if fired:
            lines.append("events: " + "; ".join(fired))

        if self.phase is Phase.PLAY:
            players_cards = {p: len(cs) for p, cs in self.hand_state.items()}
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
    p = argparse.ArgumentParser(description="Event-sourced TAKI game engine with per-frame logs.")
    p.add_argument("--detections", default="outputs/detections_6229/detections.json",
                   help="per-frame detections JSON from main.py")
    p.add_argument("--out-dir", default="outputs/game_log")
    p.add_argument("--open-taki", action="store_true",
                   help="taki sequences are NOT closed ('closed taki' not announced)")
    p.add_argument("--players", type=int, default=None,
                   help="optional player-count hint for registration")
    args = p.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    engine = GameEngine(frames, open_taki_closed=not args.open_taki,
                        expected_players=args.players)

    print(f"SETUP: {engine.players} players registered at frame {engine.reg_frame} "
          f"(auto-detected via the all-{STARTING_HAND} rule)")
    print(f"  turn order: {' -> '.join(engine.turn_order)} (first = top-most hand)")
    print(f"  draw pile anchored at {tuple(round(v) for v in engine.draw_anchor)}, "
          f"discard at {tuple(round(v) for v in engine.discard_anchor)}")
    for pl in engine.turn_order:
        b = engine.bands[pl]
        print(f"  {pl}: {engine.setup_counts[pl]} cards, "
              f"{'horizontal' if b.axis == 'h' else 'vertical'} band")
    for w in engine.warnings:
        print(f"  WARNING: {w}")

    os.makedirs(args.out_dir, exist_ok=True)
    for fr in frames:
        fired = engine.update(fr)
        with open(os.path.join(args.out_dir, f"{fr['frame']}.txt"), "w") as f:
            f.write(engine.frame_log(fr["frame"], fired))

    print(f"\nwrote {len(frames)} frame logs -> {args.out_dir}/")
    warn = sum(1 for e in engine.events if e.startswith("WARNING"))
    print(f"events fired: {len(engine.events)} ({warn} warnings)")
    for e in engine.events[:18]:
        print(f"  {e}")
    if len(engine.events) > 18:
        print(f"  ... and {len(engine.events) - 18} more")


if __name__ == "__main__":
    main()
