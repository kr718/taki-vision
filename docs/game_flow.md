# TAKI Vision — Game Analysis Flow

The logic flow an agent follows to understand a TAKI game from video.
Implemented in `src/game_engine.py`; rules reference: `docs/taki_rules.txt`.
Perception hints come from the YOLO detector (card boxes + draw pile) and the
YOLO classifier (card type) + hue voting (card color) on each crop.

```
                         ┌────────────────────────┐
                         │       SETUP PHASE      │
                         │  (first stable frames) │
                         └───────────┬────────────┘
                                     │
   1. cluster close-together cards ──┤   a hand = one spatial cluster,
      (rows/columns, ~8 cards each)  │   horizontal or vertical, not fanned
   2. players = number of clusters   │
   3. read each player's cards       │   (detector + classifier + color)
   4. locate DRAW pile ("upside")    │
   5. locate DISCARD = card cluster  │
      nearest the draw pile          │
   6. first player = TOP-MOST hand   │
   7. turn order ring = seats by     │
      angle around the table (CW)    │
                                     ▼
                         ┌────────────────────────┐
                         │       INIT PHASE       │
                         └───────────┬────────────┘
                                     │
      is the discard top a COLORED   │   wild (change_color / super_taki)
      card?  ── no ──► wait: a new   │   has no color → cannot start;
      card must be turned / drawn    │   keep watching until a colored
      (stay in INIT)                 │   card is on top
                │ yes                │
                ▼                    ▼
                         ┌────────────────────────┐
                         │       PLAY PHASE       │◄────────────────┐
                         │  (steady-state loop)   │                 │
                         └───────────┬────────────┘                 │
                                     │                              │
   every frame:                      │                              │
     - re-read hands per seat        │  counters kept at ALL times: │
     - smooth hand counts (median)   │  players, per-player cards + │
     - read discard top              │  counts, direction, pending  │
       (with persistence filter)     │  plus_2, current player      │
     - compute CURRENT PLAYER's      │                              │
       legal plays + recommendation  │                              │
     - write frame_XXXXX.txt log     │                              │
                                     │                              │
   TURN-END TRIGGERS (either one):   │                              │
     A. discard top CHANGED          │  → the player PLAYED a card  │
     B. current player's hand        │  → the player DREW a card    │
        count went UP by 1           │    (no legal play)           │
                                     │                              │
   on trigger A, apply the effect:   │                              │
     number / plain card → next player in current direction         │
     stop            → SKIP one player                              │
     change_direction→ flip CW ↔ CCW, then advance                  │
     plus            → SAME player plays again (no advance)         │
     plus_2          → pending draw += 2, advance (next must answer │
                       with plus_2 or draw the total)               │
     open_taki (not closed) → same player continues same color      │
     change_color / super_taki → active color = next colored card   │
                                     │                              │
     detection failed this frame?    │                              │
     → keep state, retry next frame ─┴──────────────────────────────┘
```

## State variables (held at all times)

| Variable        | Meaning                                                |
|-----------------|--------------------------------------------------------|
| `phase`         | SETUP / INIT / PLAY                                    |
| `players`       | number of hands found at setup                         |
| `turn_order`    | seat ring (CW by table angle, starting at top player)  |
| `current`       | whose turn it is                                       |
| `direction`     | CW or CCW (flipped by change_direction)                |
| `hands`         | per player: card list + count (median-smoothed)        |
| `discard_top`   | {type, color} of the open card (persistence-filtered)  |
| `active_color`  | color to match (unknown right after a wild)            |
| `pending_draw`  | accumulated plus_2 obligation                          |
| `draw_pile`     | present / not detected                                 |

## Outputs

- `outputs/game_log/frame_XXXXX.txt` — one annotated log per processed frame:
  full state variables + events + legal plays + recommendation.
- The same files feed `annotate_video.py --recommendations outputs/game_log`
  to render the state as a live overlay on the video.
```
