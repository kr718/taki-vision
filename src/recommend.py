"""Rule-based play recommender — the deterministic step before the LLM advisor.

Implements the legality rules and strategy guidelines from docs/taki_rules.txt
(sections 3, 4 and 8) directly in code, so recommendations can never be
illegal. Consumes the per-frame player state written by src/state_parser.py
plus the facts the vision system cannot know, supplied as CLI inputs:

  --players        how many players are playing
  --start-player   whose turn it is at the first frame (e.g. player_1)
  --direction      initial turn direction, CW or CCW
  --pending-draw   plus_2 accumulation already in effect (mostly 0)
  --open-taki      the last open_taki/super_taki was NOT closed ("closed taki"
                   not announced) -> same-color plays continue the sequence

Turn counting follows the user's spec: a turn passes when the discard-pile
top changes (e.g. change_color -> blue_3 means a play happened). Effects are
applied per event: stop skips the next player, change_direction flips the
direction, plus keeps the turn with the same player, plus_2 accumulates the
pending draw, and an unclosed open_taki lets same-color plays continue
without advancing the turn.

Output: one text file per frame (<frame_name>.txt) under --out-dir with the
current player's hand, the legal plays, and a ranked recommendation.

    python src/recommend.py --state outputs/player_state.json \
        --players 4 --start-player player_1 --direction CW
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

NUMERIC = {"1", "3", "4", "5", "6", "7", "8", "9"}
WILDS = {"super_taki", "change_color"}
COLORS = ("red", "green", "blue", "yellow")


# ------------------------------------------------------------------ cards

def split_card(name: str) -> tuple[str | None, str]:
    """'red_3' -> ('red', '3'); 'change_color' -> (None, 'change_color')."""
    if name in WILDS:
        return None, name
    color, _, ctype = name.partition("_")
    return color, ctype


def is_legal(card: str, last_type: str, active_color: str | None) -> bool:
    """Rules section 3: color match, number match, action-type match, or wild."""
    color, ctype = split_card(card)
    if ctype in WILDS:
        return True                       # 3d — wild on anything
    if active_color is not None and color == active_color:
        return True                       # 3a — same color
    if ctype == last_type:
        return True                       # 3b/3c — same number or same action
    return False


def legal_plays(hand: list[str], last_card: dict | None,
                active_color: str | None, pending_draw: int) -> list[str]:
    """All cards in `hand` that may be played right now."""
    if pending_draw > 0:
        # rules section 4: a plus_2 chain can only be answered with a plus_2
        return sorted({c for c in hand if split_card(c)[1] == "plus_2"})
    if last_card is None:
        return sorted(set(hand))
    if last_card["type"] in WILDS and active_color is None:
        # wild on top with the declared color unknown to the vision system:
        # any card could match the declaration - treat all as playable
        return sorted(set(hand))
    last_type = last_card["type"]
    return sorted({c for c in hand if is_legal(c, last_type, active_color)})


# ------------------------------------------------------------- strategy (§8)

def rank_plays(plays: list[str], hand: list[str], players_cards: dict[str, int],
               active_color: str | None, open_taki_color: str | None) -> list[tuple[str, str]]:
    """Order legal plays best-first, each with a one-line reason.

    Heuristics from rules section 8: dump from your majority color (keeps
    diversity), chain open/super taki when holding several of one color,
    hold stop/change_direction unless an opponent is close to winning,
    save wilds for when nothing else works.
    """
    color_counts = Counter(c for c, _ in map(split_card, hand) if c)
    majority = color_counts.most_common(1)[0][0] if color_counts else None
    someone_close = any(n <= 2 for p, n in players_cards.items())

    def score(card: str) -> tuple[float, str]:
        color, ctype = split_card(card)
        # continuing an unclosed taki sequence dumps a free card
        if open_taki_color and color == open_taki_color:
            return 100, f"continues the open taki ({open_taki_color}) - free extra discard"
        if ctype == "plus_2":
            return 90, "passes the plus_2 obligation on (chain grows +2)"
        if ctype == "open_taki" and color and color_counts.get(color, 0) >= 2:
            return 80, f"open taki: can chain {color_counts[color]} {color} cards this turn"
        if ctype == "super_taki" and majority and color_counts[majority] >= 3:
            return 75, f"super taki declaring {majority}: dumps {color_counts[majority]} cards"
        if ctype in ("stop", "change_direction"):
            if someone_close:
                return 70, "denies the player who is close to winning"
            return 30, "action card - better held until an opponent is low"
        if ctype in NUMERIC and color == majority:
            return 60, f"sheds from your biggest color ({majority}) - keeps options"
        if ctype in NUMERIC:
            return 50, "numeric match"
        if ctype == "plus":
            # a plus forces a second play by the same player; without a legal
            # follow-up (same color, another plus, or a wild) it forces a draw
            remaining = list(hand)
            remaining.remove(card)
            followups = [
                c for c in remaining
                if split_card(c)[0] == color            # same color as the plus
                or split_card(c)[1] in ("plus", *WILDS)  # another plus / wild
            ]
            if followups:
                return 65, f"plus: follow up with {followups[0]} (two cards this turn)"
            return 25, "plus: NO follow-up in hand - you must draw after it"
        if ctype == "change_color":
            return 20, f"wild - save it; if played, declare {majority or 'your longest color'}"
        if ctype == "super_taki":
            return 15, "wild - save it for a bigger chain"
        return 10, "playable"

    ranked = sorted({p for p in plays}, key=lambda c: -score(c)[0])
    return [(c, score(c)[1]) for c in ranked]


# ------------------------------------------------------------- turn tracking

class TurnTracker:
    """Advances the turn on each discard-pile change event (user's spec)."""

    def __init__(self, players: list[str], start: str, direction: str,
                 pending_draw: int, open_taki_open: bool):
        self.ring = players
        self.current = start
        self.direction = direction
        self.pending_draw = pending_draw
        # color of an unclosed open_taki/super_taki sequence, else None
        self.open_taki_color: str | None = None
        self._start_open = open_taki_open

    def _step(self, skip: bool = False) -> None:
        step = 1 if self.direction == "CW" else -1
        i = self.ring.index(self.current)
        i = (i + step) % len(self.ring)
        if skip:
            i = (i + step) % len(self.ring)
        self.current = self.ring[i]

    def apply_event(self, card: dict, active_color: str | None) -> None:
        """A discard-top change means a play happened; update whose turn it is."""
        color, ctype = card.get("color"), card["type"]

        # continuation of an unclosed taki sequence: same color, no turn change
        if self.open_taki_color and color == self.open_taki_color:
            if ctype == "stop":
                self._step(skip=True)
                self.open_taki_color = None
            return

        if ctype == "change_direction":
            self.direction = "CCW" if self.direction == "CW" else "CW"
            self._step()
        elif ctype == "stop":
            self._step(skip=True)
        elif ctype == "plus":
            pass  # same player must play again - turn does not advance
        elif ctype == "plus_2":
            self.pending_draw += 2
            self._step()
        elif ctype in ("open_taki", "super_taki") and self._start_open:
            # sequence left open: same-color follow-ups keep the turn
            self.open_taki_color = active_color or color
        else:
            if self.pending_draw:
                self.pending_draw = 0  # a non-plus_2 landed: chain was resolved
            self._step()


# ------------------------------------------------------------------ output

def frame_report(frame: str, tracker: TurnTracker, hands: dict[str, list[str]],
                 last_card: dict | None, active_color: str | None) -> str:
    hand = hands.get(tracker.current, [])
    players_cards = {p: len(cs) for p, cs in hands.items()}
    plays = legal_plays(hand, last_card, active_color, tracker.pending_draw)
    ranked = rank_plays(plays, hand, players_cards, active_color,
                        tracker.open_taki_color)

    lines = [
        f"frame: {frame}",
        f"turn: {tracker.current}   direction: {tracker.direction}",
        f"last card: {last_card['color']} {last_card['type']}" if last_card else "last card: (unknown)",
        f"active color: {active_color or 'undeclared (wild on top)'}",
        f"pending plus_2 draw: {tracker.pending_draw}",
        f"open taki: {tracker.open_taki_color or 'no'}",
        f"hand ({len(hand)}): {', '.join(hand) if hand else '(no cards visible)'}",
        "",
    ]
    if tracker.pending_draw and not plays:
        lines.append(f"RECOMMENDATION: draw {tracker.pending_draw} cards (no plus_2 in hand - chain resolves)")
    elif not plays:
        lines.append("RECOMMENDATION: draw 1 card (no legal play)")
    else:
        best, why = ranked[0]
        lines.append(f"RECOMMENDATION: play {best}  ({why})")
        if len(hand) == 2:
            lines.append('  -> this leaves ONE card: yell "one last card!"')
        if len(ranked) > 1:
            lines.append("other legal plays:")
            for card, why in ranked[1:]:
                lines.append(f"  - {card}  ({why})")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Rule-based TAKI play recommender.")
    p.add_argument("--state", default="outputs/player_state.json",
                   help="player state JSON from src/state_parser.py")
    p.add_argument("--players", type=int, required=True, help="number of players")
    p.add_argument("--start-player", default="player_1",
                   help="whose turn it is at the first frame")
    p.add_argument("--direction", choices=("CW", "CCW"), default="CW")
    p.add_argument("--pending-draw", type=int, default=0,
                   help="plus_2 accumulation already in effect (usually 0)")
    p.add_argument("--open-taki", action="store_true",
                   help="last open_taki/super_taki was NOT closed")
    p.add_argument("--out-dir", default="outputs/recommendations")
    args = p.parse_args(argv)

    with open(args.state) as f:
        state = json.load(f)

    ring = [s["player"] for s in state["seats"]][: args.players]
    if args.start_player not in ring:
        raise SystemExit(f"--start-player must be one of {ring}")
    tracker = TurnTracker(ring, args.start_player, args.direction,
                          args.pending_draw, args.open_taki)

    os.makedirs(args.out_dir, exist_ok=True)
    written = 0
    for entry in state["timeline"]:
        # a discard-top change at this frame = a play happened -> advance turn
        if entry.get("event"):
            tracker.apply_event(entry["event"], entry.get("active_color"))
        report = frame_report(entry["frame"], tracker, entry["hands"],
                              entry.get("last_card"), entry.get("active_color"))
        with open(os.path.join(args.out_dir, f"{entry['frame']}.txt"), "w") as f:
            f.write(report)
        written += 1

    print(f"wrote {written} frame reports -> {args.out_dir}/")
    print(f"final turn state: {tracker.current}, direction {tracker.direction}, "
          f"pending draw {tracker.pending_draw}")


if __name__ == "__main__":
    main()
