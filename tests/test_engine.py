"""Synthetic-game test for the ENGINE's arbitration - a scripted fake
detections stream, no video needed (docs/AI_prompt2.txt Part 4).

Covers the identical-card play: the deck has two copies of every card, so
playing a blue_3 ONTO a blue_3 never changes the top name - the engine must
register the play from the card leaving the current player's hand area.

    python tests/test_engine.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.taki.engine import GameEngine

CARD_W, CARD_H = 100, 140


def det(cls, x, y, name=None, conf=0.95):
    d = {"cls": cls, "conf": conf,
         "xyxy": [x, y, x + CARD_W, y + CARD_H]}
    if name:
        color, _, ctype = name.partition("_")
        if name in ("super_taki", "change_color"):
            d.update(type=name, color="multi", type_conf=0.99)
        else:
            d.update(type=ctype, color=color, type_conf=0.99)
    return d


TOP_ROW = ["blue_1", "blue_3", "red_4", "red_7", "green_5", "green_9",
           "yellow_2", "yellow_6"]                      # player_1 (top)
BOT_ROW = ["blue_3", "blue_8", "red_2", "red_9", "green_1", "green_7",
           "yellow_5", "yellow_8"]                      # player_2 (bottom)


def frame(idx, p1_cards, p2_cards, top_name):
    dets = [det("upside", 500, 500)]
    if top_name:
        dets.append(det("card", 700, 500, top_name))
    for i, name in enumerate(p1_cards):
        dets.append(det("card", 100 + i * 110, 60, name))
    for i, name in enumerate(p2_cards):
        dets.append(det("card", 100 + i * 110, 940, name))
    return {"frame": f"frame_{idx:05d}", "detections": dets}


def build_game():
    frames = []
    i = 0
    # SETUP/registration: both hands full, colored top -> game starts
    for _ in range(12):
        frames.append(frame(i, TOP_ROW, BOT_ROW, "blue_3"))
        i += 1
    # player_1 plays their OWN blue_3 onto the identical blue_3:
    # the top never changes; the card just leaves the top row
    p1_after = [c for c in TOP_ROW if c != "blue_3"]
    for _ in range(12):
        frames.append(frame(i, p1_after, BOT_ROW, "blue_3"))
        i += 1
    return frames


def test_identical_card_play():
    frames = build_game()
    eng = GameEngine(frames, players=2)
    for fr in frames:
        eng.step(fr)
    events = " | ".join(eng.events)
    assert "GAME START" in events
    assert "identical card - top unchanged" in events, events
    assert "blue_3" not in eng.state.hands["player_1"], eng.state.hands
    assert len(eng.state.hands["player_1"]) == 7
    assert eng.state.current == "player_2", eng.state.current  # turn passed
    assert not any("WARNING" in e for e in eng.events), events


def test_no_false_play_on_occlusion():
    """A full-hand occlusion (arm over the row) must NOT fire the trigger:
    the condition demands exactly one card short with the top copy missing."""
    frames = []
    i = 0
    for _ in range(12):
        frames.append(frame(i, TOP_ROW, BOT_ROW, "blue_3"))
        i += 1
    for _ in range(6):                       # arm hides the whole top row
        frames.append(frame(i, [], BOT_ROW, "blue_3"))
        i += 1
    for _ in range(6):                       # row visible again, unchanged
        frames.append(frame(i, TOP_ROW, BOT_ROW, "blue_3"))
        i += 1
    eng = GameEngine(frames, players=2)
    for fr in frames:
        eng.step(fr)
    assert "identical card" not in " | ".join(eng.events)
    assert len(eng.state.hands["player_1"]) == 8   # hand untouched
    assert eng.state.current == "player_1"          # turn never passed


def test_misread_pile_loses_to_owned_reading():
    """The frame-102 bug: player_1 plays a card the pile briefly misreads
    (as a card they only hold a RELATIVE of); the misread must NOT commit -
    the true reading, exact in their hand, wins the persistence race and
    the play is attributed to the right player with the right card."""
    frames = []
    i = 0
    for _ in range(12):                            # registration
        frames.append(frame(i, TOP_ROW, BOT_ROW, "green_2"))
        i += 1
    p1_after = [c for c in TOP_ROW if c != "green_5"]
    for _ in range(3):                             # pile misreads green_3
        frames.append(frame(i, p1_after, BOT_ROW, "green_3"))  # p1 owns only
        i += 1                                     # relatives of green_3
    for _ in range(8):                             # settles on the truth
        frames.append(frame(i, p1_after, BOT_ROW, "green_5"))
        i += 1
    eng = GameEngine(frames, players=2)
    for fr in frames:
        eng.step(fr)
    events = " | ".join(eng.events)
    assert "PLAY green_3" not in events, events    # misread never committed
    assert "PLAY green_5 by player_1" in events, events
    assert "green_5" not in eng.state.hands["player_1"]
    assert eng.state.current == "player_2"


def test_unowned_read_never_commits():
    """A pile read that NO ONE could have played (nothing similar in the
    current player's hand) must not rewrite the game."""
    frames = []
    i = 0
    for _ in range(12):
        frames.append(frame(i, TOP_ROW, BOT_ROW, "green_2"))
        i += 1
    for _ in range(10):                            # phantom read, hands unchanged
        frames.append(frame(i, TOP_ROW, BOT_ROW, "yellow_open_taki"))
        i += 1
    eng = GameEngine(frames, players=2)
    for fr in frames:
        eng.step(fr)
    assert "PLAY yellow_open_taki" not in " | ".join(eng.events)
    assert len(eng.state.hands["player_1"]) == 8
    assert eng.state.current == "player_1"          # turn never moved


if __name__ == "__main__":
    test_identical_card_play()
    print("  test_identical_card_play PASS")
    test_no_false_play_on_occlusion()
    print("  test_no_false_play_on_occlusion PASS")
    test_misread_pile_loses_to_owned_reading()
    print("  test_misread_pile_loses_to_owned_reading PASS")
    test_unowned_read_never_commits()
    print("  test_unowned_read_never_commits PASS")
    print("\nALL ENGINE TESTS PASS")
