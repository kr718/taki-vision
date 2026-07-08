"""PURE TAKI game logic - no vision, no numpy, fully unit-testable.

Every rule in docs/taki_rules.txt maps to one function here. Nothing in this
module knows about frames, detections or confidence - it operates on card
names ("red_3", "change_color"), a GameState, and committed events handed to
it by the engine's arbiter. See docs/AI_prompt2.txt Part 4.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

NUMERIC = {"1", "2", "3", "4", "5", "6", "7", "8", "9"}
WILDS = {"super_taki", "change_color"}
STARTING_HAND = 8
UNKNOWN = "unknown_card"


# ------------------------------------------------------------------- cards

def split_card(name: str) -> tuple[str | None, str]:
    """'red_3' -> ('red', '3'); 'change_color' -> (None, 'change_color')."""
    if name in WILDS or name == UNKNOWN:
        return None, name
    color, _, ctype = name.partition("_")
    return color, ctype


def card_name(color: str | None, ctype: str) -> str:
    if ctype in WILDS or ctype == UNKNOWN:
        return ctype
    return f"{color or 'unknown'}_{ctype}"


def has_color(hand: list[str], color: str | None) -> bool:
    return color is not None and any(c.startswith(f"{color}_") for c in hand)


# ---------------------------------------------------------------- legality

def is_legal(card: str, top_type: str, active_color: str | None) -> bool:
    """Rules section 3: same color / same number / same action / wild."""
    color, ctype = split_card(card)
    if ctype in WILDS:
        return True
    if active_color is not None and color == active_color:
        return True
    return ctype == top_type


def legal_plays(hand: list[str], top: str | None,
                active_color: str | None, pending_draw: int) -> list[str]:
    """All cards playable right now (rules sections 3 and 4)."""
    if pending_draw > 0:
        return sorted({c for c in hand if split_card(c)[1] == "plus_2"})
    if top is None:
        return sorted(set(hand))
    top_color, top_type = split_card(top)
    if top_type in WILDS and active_color is None:
        # wild on top, declared color unknown to us: anything could match
        return sorted(set(hand))
    return sorted({c for c in hand if is_legal(c, top_type, active_color)})


# ------------------------------------------------------------------- state

@dataclass
class GameState:
    """The full authoritative game state. Mutated ONLY by apply_play /
    apply_draw below - the vision layer never touches it directly."""
    turn_order: list[str]
    hands: dict[str, list[str]]
    current: str = ""
    direction: str = "CW"
    pending_draw: int = 0
    active_color: str | None = None
    top: str | None = None                 # discard top as a card name
    taki_color: str | None = None          # open taki/super taki sequence
    super_taki_pending: bool = False       # declared color not yet seen
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.current:
            self.current = self.turn_order[0]

    # ---- turn ring

    def advance(self, skip: bool = False) -> None:
        step = 1 if self.direction == "CW" else -1
        i = self.turn_order.index(self.current)
        i = (i + step) % len(self.turn_order)
        if skip:
            i = (i + step) % len(self.turn_order)
        self.current = self.turn_order[i]

    # ---- hand mutation with tolerant matching (classifier views disagree)

    def remove_from_hand(self, player: str, card: str) -> str | None:
        """Remove `card` from the hand; exact name, then a same-type or
        same-color relative, then an unknown placeholder. Returns what was
        removed, or None (-> the caller warns; hands never mutate silently)."""
        hand = self.hands[player]
        if card in hand:
            hand.remove(card)
            return card
        color, ctype = split_card(card)
        rel = [c for c in hand if split_card(c)[1] == ctype] or \
              ([c for c in hand if c.startswith(f"{color}_")] if color else []) or \
              ([UNKNOWN] if UNKNOWN in hand else [])
        if rel:
            hand.remove(rel[0])
            return rel[0]
        return None


# ------------------------------------------------- committed event: a PLAY

def apply_play(s: GameState, card: str) -> list[str]:
    """Commit a play of `card` by s.current. Applies removal, every action
    effect, taki flows (incl. the closing card taking effect - retroactively
    when the close is discovered late), and advances the turn. Returns
    human-readable notes for the log."""
    notes: list[str] = []
    color, ctype = split_card(card)

    # a super taki's declared color is revealed by the first follow-up card
    if s.super_taki_pending and ctype not in WILDS and color:
        s.taki_color = color
        s.super_taki_pending = False
        notes.append(f"super taki color declared: {color}")

    # unfinished taki but a DIFFERENT color landed: the sequence was closed
    # ("closed taki") and the turn had passed - the CLOSER takes effect
    # retroactively, then this card belongs to the next player
    if s.taki_color and color != s.taki_color:
        closer_type = split_card(s.top)[1] if s.top else None
        seq = s.taki_color
        s.taki_color = None
        if closer_type == "change_direction":
            s.direction = "CCW" if s.direction == "CW" else "CW"
            notes.append(f"taki ({seq}) closed on change_direction - direction -> {s.direction}")
        elif closer_type == "plus_2":
            s.pending_draw += 2
            notes.append(f"taki ({seq}) closed on plus_2 - pending draw -> {s.pending_draw}")
        else:
            notes.append(f"taki ({seq}) closed - turn passed")
        s.advance()

    player = s.current
    removed = s.remove_from_hand(player, card)
    if removed is None:
        notes.append(f"WARNING: {player} does not hold {card} - hand kept unchanged")
    elif removed != card:
        notes.append(f"played card read as {card}; matched {removed} in {player}'s hand")

    # ---- effects
    if s.taki_color and color == s.taki_color:
        if ctype == "stop":
            s.advance(skip=True)
            s.taki_color = None
            notes.append("taki ended on stop - next player skipped")
        elif not has_color(s.hands[player], s.taki_color):
            seq = s.taki_color
            s.taki_color = None
            # THE CLOSING CARD TAKES EFFECT (rules section 4)
            if ctype == "plus_2":
                s.pending_draw += 2
                s.advance()
                notes.append(f"taki ({seq}) closed on plus_2 - pending draw -> {s.pending_draw}")
            elif ctype == "change_direction":
                s.direction = "CCW" if s.direction == "CW" else "CW"
                s.advance()
                notes.append(f"taki ({seq}) closed on change_direction - direction -> {s.direction}")
            elif ctype == "plus":
                notes.append(f"taki ({seq}) closed on plus - same player plays again")
            else:
                s.advance()
                notes.append(f"taki ({seq}): no {seq} cards left - turn passes")
        else:
            notes.append(f"continues open taki ({s.taki_color})")
    elif ctype == "change_direction":
        s.direction = "CCW" if s.direction == "CW" else "CW"
        s.advance()
        notes.append(f"direction flipped -> {s.direction}")
    elif ctype == "stop":
        s.advance(skip=True)
        notes.append("next player skipped")
    elif ctype == "plus":
        notes.append("plus: same player plays again")
    elif ctype == "plus_2":
        s.pending_draw += 2
        s.advance()
        notes.append(f"pending draw -> {s.pending_draw}")
    elif ctype == "open_taki":
        if has_color(s.hands[player], color):
            s.taki_color = color
            notes.append(f"open taki ({color}): same player continues")
        else:
            s.advance()
            notes.append(f"open taki ({color}) with no {color} to chain - turn passes")
    elif ctype == "super_taki":
        s.super_taki_pending = True
        notes.append("super taki: declared color pending - same player continues")
    else:
        if s.pending_draw:
            notes.append(f"plus_2 chain resolved ({s.pending_draw} drawn)")
            s.pending_draw = 0
        s.advance()

    # active color: wilds leave it undeclared until the next colored card
    s.active_color = None if ctype in WILDS else (color or s.active_color)
    s.top = card
    if removed is not None and len(s.hands[player]) == 1:
        notes.append(f'{player} is on ONE card - must yell "one last card!"')
    if removed is not None and len(s.hands[player]) == 0:
        notes.append(f"{player} has NO cards left - WINNER!")
    return notes


# ------------------------------------------------- committed event: a DRAW

def apply_draw(s: GameState, player: str, cards: list[str], chain: bool) -> list[str]:
    """Commit a draw of `cards` (identified names or unknown_card)."""
    s.hands[player].extend(cards)
    s.hands[player].sort()
    notes = [f"drew the accumulated {len(cards)} (plus_2 chain resolved)" if chain
             else "no legal play - drew 1"]
    if chain:
        s.pending_draw = 0
    s.advance()
    return notes


def must_draw_chain(s: GameState) -> bool:
    """Rules: a pending chain with no plus_2 in hand = forced draw."""
    return (s.pending_draw > 0
            and not any(split_card(c)[1] == "plus_2" for c in s.hands[s.current]))


# ------------------------------------------------------------- provenance

def ownership(hand: list[str], card: str) -> str:
    """How strongly the hand supports having just played `card`.

    "exact"    - the exact card is in the hand
    "relative" - a same-type or same-color card is (the pile classifier and
                 the hand classifier can disagree on one attribute), or an
                 unknown_card placeholder could be it
    "none"     - nothing in the hand could plausibly be this card

    The arbiter uses this to gate play commits: the discard may only change
    to a card that CAME FROM the current player's hand - a misread that no
    one could have played must never rewrite the game.
    """
    if card in hand:
        return "exact"
    color, ctype = split_card(card)
    if any(split_card(c)[1] == ctype for c in hand):
        return "relative"
    if color and any(c.startswith(f"{color}_") for c in hand):
        return "relative"
    if UNKNOWN in hand:
        return "relative"
    return "none"


# --------------------------------------------------------------- standings

def favorite_to_win(hands: dict[str, list[str]]) -> tuple[list[str], int]:
    """The player(s) closest to winning: fewest cards in hand (goal: zero).
    Returns (favorites, card_count) - more than one favorite means a tie."""
    fewest = min(len(h) for h in hands.values())
    return [p for p, h in hands.items() if len(h) == fewest], fewest


# ------------------------------------------------------------ recommending

def recommend(s: GameState) -> list[tuple[str, str]]:
    """Ranked legal plays with one-line reasons (rules section 8)."""
    hand = s.hands[s.current]
    plays = legal_plays(hand, s.top, s.active_color, s.pending_draw)
    if not plays:
        n = s.pending_draw or 1
        return [("draw", f"no legal play - draw {n}")]
    counts = Counter(c for c, _ in map(split_card, hand) if c)
    majority = counts.most_common(1)[0][0] if counts else None
    someone_low = any(len(h) <= 2 for p, h in s.hands.items() if p != s.current)

    def score(card: str) -> tuple[float, str]:
        color, ctype = split_card(card)
        if s.taki_color and color == s.taki_color:
            return 100, f"continues the open taki ({s.taki_color})"
        if ctype == "plus_2" and s.pending_draw:
            return 90, "passes the plus_2 obligation on"
        if ctype == "open_taki" and color and counts.get(color, 0) >= 2:
            return 80, f"open taki: chains {counts[color]} {color} cards"
        if ctype == "super_taki" and majority and counts[majority] >= 3:
            return 75, f"super taki declaring {majority}: dumps {counts[majority]}"
        if ctype in ("stop", "change_direction"):
            return (70, "denies the low-card opponent") if someone_low else \
                   (30, "action card - better held")
        if ctype == "plus":
            rest = list(hand); rest.remove(card)
            follow = [c for c in rest if split_card(c)[0] == color
                      or split_card(c)[1] in ("plus", *WILDS)]
            if follow:
                return 65, f"plus: follow up with {follow[0]} (two cards)"
            return 25, "plus: NO follow-up - you must draw after it"
        if ctype in NUMERIC and color == majority:
            return 60, f"sheds from your biggest color ({majority})"
        if ctype in NUMERIC:
            return 50, "numeric match"
        if ctype == "change_color":
            return 20, f"wild - declare {majority or 'your longest color'}"
        return 15, "playable"

    ranked = sorted(set(plays), key=lambda c: -score(c)[0])
    return [(c, score(c)[1]) for c in ranked]
