"""Synthetic-game tests for the PURE rules layer - every bug fixed during
the v1 sessions becomes a millisecond regression test here. No video needed.

    python tests/test_rules.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.taki.rules import (GameState, apply_draw, apply_play, legal_plays,
                            must_draw_chain, recommend)


def game(**kw):
    d = dict(turn_order=["player_1", "player_2", "player_3", "player_4"],
             hands={f"player_{i}": [] for i in range(1, 5)})
    d.update(kw)
    return GameState(**d)


def test_legality():
    hand = ["red_3", "blue_plus_2", "yellow_stop", "change_color"]
    assert legal_plays(hand, "red_7", "red", 0) == ["change_color", "red_3"]
    # plus_2 chain answerable only by plus_2
    assert legal_plays(hand, "green_plus_2", "green", 4) == ["blue_plus_2"]
    # wild on top with unknown declared color: everything is playable
    assert legal_plays(hand, "change_color", None, 0) == sorted(set(hand))
    # same action type across colors
    assert "yellow_stop" in legal_plays(hand, "blue_stop", "blue", 0)


def test_stop_direction_plus():
    s = game(hands={"player_1": ["red_stop", "x_y"], "player_2": ["a_b"],
                    "player_3": ["c_d"], "player_4": ["e_f"]})
    apply_play(s, "red_stop")            # p1 plays stop -> p2 skipped
    assert s.current == "player_3"
    apply_play(s, "red_change_direction")  # p3 flips -> CCW -> back to p2
    assert s.direction == "CCW" and s.current == "player_2"
    apply_play(s, "red_plus")            # plus keeps the player
    assert s.current == "player_2"


def test_plus2_chain_accumulates_and_resolves():
    s = game(hands={"player_1": ["blue_plus_2"], "player_2": ["yellow_plus_2"],
                    "player_3": ["green_1"], "player_4": []})
    apply_play(s, "blue_plus_2")
    assert s.pending_draw == 2 and s.current == "player_2"
    apply_play(s, "yellow_plus_2")
    assert s.pending_draw == 4 and s.current == "player_3"
    assert must_draw_chain(s)            # p3 has no plus_2 -> forced draw
    apply_draw(s, "player_3", ["a_1", "b_2", "unknown_card", "unknown_card"], chain=True)
    assert s.pending_draw == 0 and len(s.hands["player_3"]) == 5
    assert s.current == "player_4"       # turn passed only after the draw


def test_taki_closing_card_takes_effect():
    # the v1 bug: a red plus_2 closing an open taki must start the chain
    s = game(turn_order=["player_1", "player_2"],
             hands={"player_1": ["red_open_taki", "red_1", "red_plus_2"],
                    "player_2": ["blue_plus_2"]})
    apply_play(s, "red_open_taki")
    assert s.taki_color == "red" and s.current == "player_1"
    apply_play(s, "red_1")               # continues, still has a red
    assert s.current == "player_1"
    apply_play(s, "red_plus_2")          # last red: closes AND acts
    assert s.taki_color is None
    assert s.pending_draw == 2
    assert s.current == "player_2"
    apply_play(s, "blue_plus_2")         # answered -> 4
    assert s.pending_draw == 4 and s.current == "player_1"


def test_taki_retroactive_close_on_change_direction():
    # user rule: change_direction can be the last card of a taki - and if the
    # close is only discovered when a different color lands, it still acts
    s = game(turn_order=["player_1", "player_2", "player_3"],
             hands={"player_1": ["green_open_taki", "green_change_direction",
                                 "green_9"],
                    "player_2": ["yellow_5"], "player_3": []})
    apply_play(s, "green_open_taki")
    apply_play(s, "green_change_direction")   # still holds green_9 -> continues
    assert s.taki_color == "green" and s.current == "player_1"
    before = s.direction
    apply_play(s, "yellow_5")                 # different color: closed earlier
    assert s.direction != before              # closer acted retroactively
    assert s.taki_color is None


def test_super_taki_declared_color_from_followup():
    s = game(turn_order=["player_1", "player_2"],
             hands={"player_1": ["super_taki", "red_8", "red_6"],
                    "player_2": []})
    apply_play(s, "super_taki")
    assert s.super_taki_pending and s.current == "player_1"
    apply_play(s, "red_8")
    assert s.taki_color == "red" and not s.super_taki_pending
    apply_play(s, "red_6")                    # last red closes -> turn passes
    assert s.current == "player_2"


def test_tolerant_matching_and_one_last_card():
    s = game(turn_order=["player_1", "player_2"],
             hands={"player_1": ["green_3", "red_7"], "player_2": []})
    notes = apply_play(s, "red_3")            # read as red_3; hand has green_3
    assert any("matched green_3" in n for n in notes)
    assert any("one last card" in n for n in notes)
    assert s.hands["player_1"] == ["red_7"]


def test_favorite_to_win():
    from src.taki.rules import favorite_to_win
    favs, n = favorite_to_win({"player_1": ["a", "b"], "player_2": ["c", "d", "e"]})
    assert favs == ["player_1"] and n == 2
    favs, n = favorite_to_win({"player_1": ["a"], "player_2": ["b"]})
    assert set(favs) == {"player_1", "player_2"} and n == 1   # tie
    favs, n = favorite_to_win({"player_1": [], "player_2": ["b"]})
    assert favs == ["player_1"] and n == 0                     # winner


def test_plus_followup_recommendation():
    s = game(turn_order=["player_1", "player_2"],
             hands={"player_1": ["blue_plus"], "player_2": ["a_b"] * 5},
             top="blue_1", active_color="blue")
    (card, why), = recommend(s)[:1]
    assert card == "blue_plus" and "must draw after" in why


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  {fn.__name__} PASS")
    print(f"\nALL {len(fns)} RULES TESTS PASS")
