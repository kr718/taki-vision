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
PLAY_HOLD_MAX = 8            # frames to wait for hand-count evidence of a play
MULTI_DRAW_TIMEOUT = 48      # frames to wait for a multi-card draw to finish
DRAW_PERSISTENCE = 4         # consecutive frames a +1 count must hold to be a draw
CLASSIFIER_MIN_CONF = 0.55   # a classification below this is not real info
                             # (phantom edge boxes read ~0.4; real cards >0.9)
BAND_CROSS_TOL = 0.7         # band half-width, in card-diagonal units
BAND_ALONG_GROWTH = 4.5      # how far a band may extend along its axis (diagonals)
                             # (must fit a hand that grows by a 4-card draw)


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


def _iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["xyxy"]
    bx1, by1, bx2, by2 = b["xyxy"]
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def dedup_cards(cards: list[dict], iou_thr: float = 0.40) -> list[dict]:
    """Drop double-detections of the same physical card.

    Two heavily-overlapping boxes with the same type+color are one card
    detected twice (the "red_4 registers twice" bug) — keep the higher
    confidence one.
    """
    keep: list[dict] = []
    for d in sorted(cards, key=lambda d: -d.get("conf", 0)):
        dup = any(
            (_iou(k, d) > iou_thr
             and k.get("type") == d.get("type") and k.get("color") == d.get("color"))
            # near-total overlap is one physical card even when the two boxes
            # were CLASSIFIED differently (double-box with disagreeing labels)
            or _iou(k, d) > 0.65
            for k in keep
        )
        if not dup:
            keep.append(d)
    return keep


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
        # open_taki_closed is retained for call compatibility; the engine now
        # always follows the standard flow: the taki player keeps discarding
        # the color until it runs out, then the turn passes
        self.frames = frames
        self.warnings: list[str] = []
        self._super_taki_pending = False
        self._draw_missing_streak = 0
        self._draw_lost_warned = False
        # active multi-card draw: (player, target_count, cards_owed, deadline)
        self._multi_draw: tuple[str, int, int, int] | None = None
        self._draw_streak = 0  # consecutive frames the current player reads +1
        self._turn_baseline: int | None = None  # obs count at turn start

        diags = [math.dist((d["xyxy"][0], d["xyxy"][1]), (d["xyxy"][2], d["xyxy"][3]))
                 for fr in frames[:80] for d in fr["detections"] if d["cls"] == "card"]
        self._diag = _median(diags) if diags else 180.0

        # --- 1. draw-pile anchor (independent of hands)
        ups = [_center(d) for fr in frames for d in fr["detections"] if d["cls"] == "upside"]
        if not ups:
            raise SystemExit("SETUP failed: draw pile (upside) never detected")
        self.draw_anchor = (_median([x for x, _ in ups]), _median([y for _, y in ups]))
        self._pile_radius = self._diag * 0.9

        # --- 2. SEED REGISTRATION (primary): each card + its 7 nearest
        #     neighbours forms a candidate hand; a frame registers when the
        #     table partitions into N clean groups of exactly 8. This both
        #     finds the players (auto-N) and fixes their bands + hands.
        seed = self._register_seed(frames, expected_players)
        if seed is not None:
            self.reg_frame, groups = seed
            self.players = len(groups)
            self.bands, start_hands = self._bands_from_groups(groups)
            self.setup_mode = "seed-8"
        else:
            # fallback: global seat anchoring + band counting (older path)
            self.warnings.append(
                "seed registration found no frame that partitions into clean "
                "groups of 8 - falling back to global seat anchoring")
            seats = anchor_seats(frames, expected=expected_players,
                                 min_hand=3, max_hand=10)
            if not seats:
                raise SystemExit("SETUP failed: no player hands found in the video")
            self.players = len(seats)
            if expected_players is None:
                self.warnings.append(
                    f"player count auto-estimated as {self.players} - pass "
                    f"--players to pin it")
            self.bands = self._build_bands(frames, seats)
            self.setup_mode = "fallback"
        self.turn_order = list(self.bands)

        # --- 3. discard anchor (bands exclude hand cards from the search)
        self.discard_anchor = self._anchor_discard(frames)

        # --- 4. fallback path still needs a registration frame + hands
        if seed is None:
            self.reg_frame, start_hands = self._register(frames)

        # authoritative, event-sourced hands — the rules GUARANTEE 8 cards per
        # player at the start, so the count is enforced by construction:
        # detector misses become unknown_card placeholders whose identities
        # resolve later (plays and draws prefer consuming unknown_card)
        for p, cs in start_hands.items():
            if len(cs) < STARTING_HAND:
                missing = STARTING_HAND - len(cs)
                cs.extend(["unknown_card"] * missing)
                self.warnings.append(
                    f"{p} registered {STARTING_HAND - missing} visible cards - "
                    f"padded to {STARTING_HAND} with {missing} unknown_card "
                    f"(rule: every player starts with 8)")
            elif len(cs) > STARTING_HAND:
                # the rule says exactly 8: drop the weakest reads (phantom
                # low-confidence boxes) down to the guaranteed count
                self._assign(frames[self.reg_frame]["detections"])
                dets = sorted(self._last_assign_dets.get(p, []),
                              key=lambda d: -d.get("conf", 0))
                if len(dets) >= STARTING_HAND:
                    kept = sorted(card_name(d) for d in dets[:STARTING_HAND])
                    dropped = len(cs) - STARTING_HAND
                    start_hands[p] = kept
                    self.warnings.append(
                        f"{p} registered {len(cs)} cards (> {STARTING_HAND}) - "
                        f"dropped the {dropped} lowest-confidence read(s) "
                        f"(rule: every player starts with 8)")
                else:
                    self.warnings.append(
                        f"{p} registered {len(cs)} cards (> {STARTING_HAND}) - "
                        f"kept as-is; check for band bleed")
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
        self._play_hold = 0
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
            # ROBUST TRIM: pooled frames occasionally include merged clusters,
            # which would bloat the band until it swallows neighbouring hands.
            # A hand is one row/column: keep only cards near the cross-axis
            # median before fixing the band geometry.
            centers = [_center(d) for d in cards]
            xs = [x for x, _ in centers]
            ys = [y for _, y in centers]
            horizontal = (max(xs) - min(xs)) >= (max(ys) - min(ys))
            cross_vals = ys if horizontal else xs
            med = _median(cross_vals)
            trimmed = [d for d, cv in zip(cards, cross_vals)
                       if abs(cv - med) <= self._diag * 0.8]
            bands[f"player_{seat_num}"] = Band(trimmed or cards, self._diag)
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
        first_tol: tuple | None = None   # earliest near-perfect candidate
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
            if dev <= tolerable and i >= REG_WINDOW and first_tol is None:
                first_tol = (i, dev, observed)
            # give a PERFECT window a grace period to appear before settling
            # for the near-perfect candidate
            if first_tol is not None and i >= first_tol[0] + 60:
                ti, tdev, thands = first_tol
                self.warnings.append(
                    f"registration: accepted early frame {ti} with hand sizes "
                    f"{ {p: len(cs) for p, cs in thands.items()} } "
                    f"(deviation {tdev} from all-{STARTING_HAND}; no perfect "
                    f"window appeared within the grace period)")
                return ti, {p: sorted(cs) for p, cs in thands.items()}
        sizes = {p: len(cs) for p, cs in best_hands.items()}
        self.warnings.append(
            f"registration: no window where every hand reads exactly "
            f"{STARTING_HAND} cards; best frame {best_i} has hand sizes "
            f"{sizes} - tracked hands start from there")
        return best_i, {p: sorted(cs) for p, cs in best_hands.items()}

    def _register_seed(self, frames, expected: int | None):
        """Seed grouping: a card and its 7 nearest neighbours = one hand.

        A frame registers when every non-pile card lands in a clean group of
        exactly STARTING_HAND chain-compact cards (leftovers allowed only in
        the pile vicinity), stable for REG_WINDOW frames.
        """
        hits, last_n = 0, None
        for i, fr in enumerate(frames):
            cards = dedup_cards([d for d in fr["detections"]
                                 if d["cls"] == "card" and "type" in d
                                 and d.get("type_conf", 0) >= CLASSIFIER_MIN_CONF])
            table = [d for d in cards
                     if math.dist(_center(d), self.draw_anchor) > self._pile_radius * 0.8]
            groupable = [d for d in table
                         if math.dist(_center(d), self.draw_anchor) > self._pile_radius * 3.5]
            if len(groupable) < STARTING_HAND * 2:
                hits = 0
                continue

            unused = list(range(len(groupable)))
            centers = [_center(d) for d in groupable]
            groups, ok = [], True
            while len(unused) >= STARTING_HAND:
                # seed = the unused card with the tightest 7-nearest radius
                def radius7(i0):
                    ds = sorted(math.dist(centers[i0], centers[j])
                                for j in unused if j != i0)
                    return ds[STARTING_HAND - 2]
                seed_i = min(unused, key=radius7)
                near = sorted((j for j in unused if j != seed_i),
                              key=lambda j: math.dist(centers[seed_i], centers[j]))
                group = [seed_i] + near[:STARTING_HAND - 1]
                # chain-compact: every member near another member (a real row)
                if any(min(math.dist(centers[a], centers[b])
                           for b in group if b != a) > self._diag * 1.6
                       for a in group):
                    ok = False
                    break
                groups.append([groupable[j] for j in group])
                unused = [j for j in unused if j not in group]
            if ok and unused:
                ok = False  # leftover cards outside the pile vicinity
            if not ok or len(groups) < 2 or (expected and len(groups) != expected):
                hits = 0
                continue
            hits = hits + 1 if len(groups) == last_n or last_n is None else 1
            last_n = len(groups)
            if hits >= REG_WINDOW:
                return i, groups
        return None

    def _bands_from_groups(self, groups):
        """Bands + starting hands straight from the registration groups."""
        cents = [Band(g, self._diag).center for g in groups]
        cx = sum(x for x, _ in cents) / len(cents)
        cy = sum(y for _, y in cents) / len(cents)
        order = sorted(range(len(groups)),
                       key=lambda i: math.atan2(cents[i][1] - cy, cents[i][0] - cx))
        top_i = min(order, key=lambda i: cents[i][1])
        order = order[order.index(top_i):] + order[:order.index(top_i)]
        bands, hands = {}, {}
        for seat_num, i in enumerate(order, start=1):
            p = f"player_{seat_num}"
            bands[p] = Band(groups[i], self._diag)
            hands[p] = sorted(card_name(d) for d in groups[i])
        return bands, hands

    def _anchor_discard(self, frames):
        """Discard anchor from the EARLY window: at game start the start card
        sits alone on the true spot; mid-game tosses land offset and would
        smear a whole-video median."""
        def collect(seg):
            cand = []
            for fr in seg:
                for d in fr["detections"]:
                    if d["cls"] != "card":
                        continue
                    c = _center(d)
                    if math.dist(c, self.draw_anchor) > self._pile_radius * 3.5:
                        continue
                    if any(b.contains(c) for b in self.bands.values()):
                        continue
                    if math.dist(c, self.draw_anchor) > self._pile_radius * 0.6:
                        cand.append(c)
            return cand

        early = collect(frames[:max(30, len(frames) // 5)])
        cand = early if len(early) >= 5 else collect(frames)
        if len(early) < 5:
            self.warnings.append(
                "discard anchor: too few early sightings on the spot - "
                "anchored from the whole video instead")
        if cand:
            return (_median([x for x, _ in cand]), _median([y for _, y in cand]))
        return (self.draw_anchor[0] + self._pile_radius * 1.6, self.draw_anchor[1])

    # ------------------------------------------- per-card region assignment

    def _assign(self, dets) -> tuple[dict[str, list[str]], dict | None]:
        """Observed hands (exclusive band membership) + the discard-spot top."""
        hands: dict[str, list[str]] = {p: [] for p in self.turn_order}
        hand_dets: dict[str, list[dict]] = {p: [] for p in self.turn_order}
        pile: list[dict] = []
        # a low-confidence classification is not real information: phantom
        # boxes at the table edge classify weakly (e.g. a 0.42 "yellow_5")
        # and must never enter a hand count or the pile
        cards = dedup_cards([
            d for d in dets
            if d["cls"] == "card" and "type" in d
            and d.get("type_conf", 0) >= CLASSIFIER_MIN_CONF
        ])
        for d in cards:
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
            hand_dets[owner].append(d)

        # NEIGHBOUR RULE: a hand is one contiguous row - every card must sit
        # near another card of the same hand. A detection inside the band's
        # rectangle but chain-disconnected from the hand's main group is a
        # ghost (reflection, glare, stray box) and is discarded.
        for p, ds in hand_dets.items():
            hand_dets[p] = self._largest_chain(ds)
            hands[p] = sorted(card_name(d) for d in hand_dets[p])
        self._last_assign_dets = hand_dets

        top = None
        if pile:
            d = max(pile, key=lambda d: d.get("type_conf", 0))
            top = {"type": d["type"], "color": d.get("color", "unknown")}
        return hands, top

    def _largest_chain(self, ds: list[dict]) -> list[dict]:
        """Keep the largest chain-connected group of cards (link <= 1.7 diag);
        isolated stragglers inside the band are artifacts, not hand cards."""
        if len(ds) <= 1:
            return ds
        centers = [_center(d) for d in ds]
        parent = list(range(len(ds)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        link = self._diag * 1.7
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                if math.dist(centers[i], centers[j]) <= link:
                    parent[find(i)] = find(j)
        groups: dict[int, list[dict]] = {}
        for i, d in enumerate(ds):
            groups.setdefault(find(i), []).append(d)
        return max(groups.values(),
                   key=lambda g: (len(g), sum(d.get("conf", 0) for d in g)))

    # ------------------------------------------------------- turn helpers

    def _advance(self, skip: bool = False) -> None:
        step = 1 if self.direction == "CW" else -1
        i = self.turn_order.index(self.current)
        i = (i + step) % self.players
        if skip:
            i = (i + step) % self.players
        self.current = self.turn_order[i]
        self._draw_streak = 0
        self._turn_baseline = None  # re-measured at the start of the new turn

    def _smoothed_count(self, player: str) -> int:
        hist = self._count_hist[player]
        return _median(hist) if hist else len(self.hand_state[player])

    # -------------------------------------------------------- PLAY events

    def _has_color(self, player: str, color: str | None) -> bool:
        return color is not None and any(
            c.startswith(f"{color}_") for c in self.hand_state[player])

    def _apply_play(self, card: dict) -> list[str]:
        """The discard top changed: validate against the current player's
        tracked hand, remove the played card, apply the action effect."""
        color, ctype = card.get("color"), card["type"]
        fired: list[str] = []

        # a super_taki's declared color is revealed by the first follow-up card
        if self._super_taki_pending and ctype not in WILDS \
                and color not in (None, "multi", "unknown"):
            self.open_taki_color = color
            self._super_taki_pending = False
            fired.append(f"(super taki color declared: {color})")

        # an unfinished taki sequence but a DIFFERENT color landed: the
        # sequence was closed ("closed taki" announced) and the turn had
        # already passed - this card belongs to the next player. The card
        # that CLOSED the sequence takes effect as the last played card,
        # so apply its action retroactively.
        if self.open_taki_color and color != self.open_taki_color:
            seq_color = self.open_taki_color
            self.open_taki_color = None
            closer = self.last_card["type"] if self.last_card else None
            if closer == "change_direction":
                self.direction = "CCW" if self.direction == "CW" else "CW"
                fired.append(f"taki ({seq_color}) closed on change_direction - "
                             f"its action applies: direction -> {self.direction}")
            elif closer == "plus_2":
                self.pending_draw += 2
                fired.append(f"taki ({seq_color}) closed on plus_2 - its action "
                             f"applies: pending draw -> {self.pending_draw}")
            else:
                fired.append(f"taki ({seq_color}) closed - turn passed")
            self._advance()

        played_by = self.current
        name = top_name(card)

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
            seq_color = self.open_taki_color
            if ctype == "stop":
                self._advance(skip=True)
                self.open_taki_color = None
                note = "taki sequence ended on stop - next player skipped"
            elif not self._has_color(played_by, seq_color):
                # the sequence ends here, and per the rules THE CLOSING CARD
                # TAKES EFFECT as the last played card - the next player must
                # respond to its action (e.g. a closing plus_2 starts a chain)
                self.open_taki_color = None
                if ctype == "plus_2":
                    self.pending_draw += 2
                    self._advance()
                    note = (f"taki ({seq_color}) closed on plus_2 - its action "
                            f"applies: pending draw -> {self.pending_draw}")
                elif ctype == "change_direction":
                    self.direction = "CCW" if self.direction == "CW" else "CW"
                    self._advance()
                    note = (f"taki ({seq_color}) closed on change_direction - "
                            f"direction -> {self.direction}")
                elif ctype == "plus":
                    note = (f"taki ({seq_color}) closed on plus - same player "
                            f"plays one more card")
                else:
                    self._advance()
                    note = (f"continues open taki ({seq_color}); no "
                            f"{seq_color} cards left - turn passes")
            else:
                note = f"continues open taki ({seq_color})"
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
        elif ctype == "open_taki":
            # same player now discards every card of this color, one after
            # another; the turn passes when their cards of the color run out
            if self._has_color(played_by, color):
                self.open_taki_color = color
                note = f"open taki ({color}): same player continues discarding {color}"
            else:
                note = f"open taki ({color}) but no {color} cards to chain - turn passes"
                self._advance()
        elif ctype == "super_taki":
            # acts as an open taki for a declared color; we learn the color
            # from the player's next discard
            self._super_taki_pending = True
            note = "super taki: same player continues - declared color pending"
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
        """The CURRENT player's observed count rose DURING THEIR TURN: they
        drew. The count is measured against a baseline taken at the start of
        the turn, so a standing observation drift (a miscount that was
        already there when the turn began) can never pass the turn; the +1
        must also PERSIST for DRAW_PERSISTENCE consecutive raw frames."""
        hist = self._obs_hist[self.current]
        if self._turn_baseline is None:
            if len(hist) >= SMOOTH_WINDOW:
                # never below the tracked count: a momentary dip at turn
                # start must not make the normal count look like a draw,
                # and a standing ghost must raise the bar, not the tracked
                self._turn_baseline = max(
                    _median([len(o) for o in hist]),
                    len(self.hand_state[self.current]))
            return None
        baseline = self._turn_baseline
        tracked = len(self.hand_state[self.current])
        raw = len(hist[-1]) if hist else baseline
        if raw >= baseline + 1:
            self._draw_streak += 1
        else:
            self._draw_streak = 0
        needed = DRAW_PERSISTENCE
        if self.pending_draw and any(c.endswith("_plus_2")
                                     for c in self.hand_state[self.current]):
            # they hold an answer to the chain - playing it is far likelier
            # than choosing to draw, so demand much longer draw evidence
            needed = DRAW_PERSISTENCE * 5
        if self._draw_streak >= needed \
                and self._smoothed_count(self.current) >= baseline + 1:
            drew = self.current
            if self.pending_draw:
                # a resolved plus_2 chain draws N cards - that takes TIME, so
                # the turn is HELD until the player finishes picking them up
                # (their observed count reaches tracked + N, or a timeout)
                n = self.pending_draw
                self.pending_draw = 0
                self._multi_draw = (drew, tracked + n, n,
                                    self._frame_idx + MULTI_DRAW_TIMEOUT)
                return (f"DRAW started by {drew}: drawing the accumulated {n} "
                        f"cards (turn held until finished)")
            # single draw: quick, resolve immediately
            obs = Counter(self._obs_hist[drew][-1]) if self._obs_hist[drew] else Counter()
            new = list((obs - Counter(self.hand_state[drew])).elements())
            gained = [new[0] if new else "unknown_card"]
            self.hand_state[drew].extend(gained)
            self.hand_state[drew].sort()
            self._advance()
            return f"DRAW by {drew} (+{', '.join(gained)})  [no legal play - drew 1]"
        return None

    # ---------------------------------------------------- per-frame update

    def update(self, frame: dict) -> list[str]:
        self._frame_idx += 1
        dets = frame["detections"]
        self.draw_pile_present = any(d["cls"] == "upside" for d in dets)

        # pile-lost watchdog: the anchors stay valid (a card appearing on the
        # discard spot is still treated as a play), but the loss is warned -
        # an exhausted draw pile means the discard must be reshuffled (rules)
        if self.draw_pile_present:
            self._draw_missing_streak = 0
            self._draw_lost_warned = False
        else:
            self._draw_missing_streak += 1

        observed, top = self._assign(dets)
        for p, cards in observed.items():
            self._obs_hist[p].append(cards)
            self._count_hist[p].append(len(cards))

        fired: list[str] = []
        if (self.phase is Phase.PLAY and self._draw_missing_streak == 5
                and not self._draw_lost_warned):
            self._draw_lost_warned = True
            fired.append("WARNING: draw pile no longer detected - exhausted or "
                         "occluded; anchors stay in effect (an exhausted pile "
                         "means the discard is reshuffled, top card kept)")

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

        # ---- resolve unknown_card placeholders: when vision STABLY sees a
        #      card that isn't in a player's tracked hand while an
        #      unknown_card slot is open, give the unknown its identity
        #      (count unchanged - naming only, so the invariant holds)
        for p in self.turn_order:
            if "unknown_card" not in self.hand_state[p]:
                continue
            window = list(self._obs_hist[p])
            if len(window) < 3:
                continue
            known = Counter(c for c in self.hand_state[p] if c != "unknown_card")
            stable_extra = None
            for cand_card in set(window[-1]):
                extra = Counter(window[-1]) - known
                if cand_card in extra and sum(
                        1 for obs in window if cand_card in (Counter(obs) - known)) >= 3:
                    stable_extra = cand_card
                    break
            if stable_extra:
                self.hand_state[p].remove("unknown_card")
                self.hand_state[p].append(stable_extra)
                self.hand_state[p].sort()
                fired.append(f"(resolved an unknown card in {p}'s hand as {stable_extra})")

        # ---- an active multi-card draw HOLDS the game: no plays, no other
        #      draws, no turn change until the drawing player has picked up
        #      everything they owe (or the timeout expires)
        if self._multi_draw is not None:
            drew, target, owed, deadline = self._multi_draw
            done = self._smoothed_count(drew) >= target
            # a PLAY observed on the discard during the hold means the
            # drawing is over (some drawn cards may simply not be visible) -
            # finalize the draw and let the play process, or real turns get
            # swallowed while the hold waits for cards that never appear
            played_during = False
            if top is not None and top != self.last_card:
                if top == self._candidate:
                    self._candidate_streak += 1
                else:
                    self._candidate, self._candidate_streak = top, 1
                if self._candidate_streak >= TOP_PERSISTENCE:
                    played_during = True
            if done or played_during or self._frame_idx >= deadline:
                obs = Counter(self._obs_hist[drew][-1]) if self._obs_hist[drew] else Counter()
                new = list((obs - Counter(self.hand_state[drew])).elements())
                gained = new[:owed] + ["unknown_card"] * max(0, owed - len(new))
                self.hand_state[drew].extend(gained)
                self.hand_state[drew].sort()
                # the drawing period filled the observation windows with
                # in-motion garbage (cards crossing bands mid-air) - flush
                # them so no phantom draw fires on the next player
                for p in self.turn_order:
                    self._obs_hist[p].clear()
                    self._count_hist[p].clear()
                self._advance()
                if done:
                    suffix = ""
                elif played_during:
                    suffix = " (closed by the next play - some cards unseen)"
                else:
                    suffix = " (timeout - some cards may be unseen)"
                fired.append(f"DRAW finished by {drew} (+{', '.join(gained)})  "
                             f"[plus_2 chain resolved{suffix}]")
                self._multi_draw = None
                if played_during:
                    self._prev_card = self.last_card
                    fired.extend(self._apply_play(top))
                self._candidate, self._candidate_streak = None, 0
                self.events.extend(fired)
            return fired

        # ---- rules-driven forced draw: a pending plus_2 chain with NO plus_2
        #      in the current player's hand means they MUST draw the total -
        #      no vision trigger needed (and none can misfire)
        if (self.pending_draw and self._multi_draw is None
                and not any(c.endswith("_plus_2") for c in self.hand_state[self.current])):
            n = self.pending_draw
            self.pending_draw = 0
            tracked = len(self.hand_state[self.current])
            self._multi_draw = (self.current, tracked + n, n,
                                self._frame_idx + MULTI_DRAW_TIMEOUT)
            fired.append(f"DRAW started by {self.current}: no plus_2 to answer "
                         f"with - must draw the accumulated {n} (turn held)")
            self.events.extend(fired)
            return fired

        # ---- PLAY: trigger A (discard changed) with persistence filter AND
        #      the card-movement rule: a play only counts once the current
        #      player's hand evidence shows a card actually left it
        if top is not None and top != self.last_card:
            needed = REVERT_PERSISTENCE if top == self._prev_card else TOP_PERSISTENCE
            if top == self._candidate:
                self._candidate_streak += 1
            else:
                self._candidate, self._candidate_streak = top, 1
                self._play_hold = 0
            if self._candidate_streak >= needed:
                tracked = len(self.hand_state[self.current])
                obs_now = (len(self._obs_hist[self.current][-1])
                           if self._obs_hist[self.current] else tracked)
                moved = (obs_now < tracked
                         or self._smoothed_count(self.current) < tracked
                         or top_name(top) in self.hand_state[self.current])
                if moved or self._play_hold >= PLAY_HOLD_MAX:
                    if not moved:
                        fired.append(
                            f"WARNING: discard changed but {self.current}'s hand "
                            f"count never dropped - accepting the play after "
                            f"{PLAY_HOLD_MAX} held frames")
                    self._prev_card = self.last_card
                    fired.extend(self._apply_play(top))
                    self._candidate, self._candidate_streak = None, 0
                    self._play_hold = 0
                else:
                    self._play_hold += 1
        else:
            self._candidate, self._candidate_streak = None, 0
            self._play_hold = 0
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
        if self._multi_draw is not None:
            drew, _, owed, _ = self._multi_draw
            lines.append(f">> {drew} IS DRAWING {owed} CARDS - turn held until finished <<")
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
    p.add_argument("--players", type=int, default=None,
                   help="optional player-count hint for registration")
    args = p.parse_args(argv)

    with open(args.detections) as f:
        frames = json.load(f)

    engine = GameEngine(frames, expected_players=args.players)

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
