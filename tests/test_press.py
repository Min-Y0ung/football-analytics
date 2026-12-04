import numpy as np
import pandas as pd

from opress.dfl import HZ
from opress.press import detect_presses, ghost_position


def synthetic_match(seconds=10):
    """Team A (id 'A') holds the ball at the origin; defender B1 runs at the carrier."""
    T = seconds * HZ
    t = np.arange(T) / HZ
    players = pd.DataFrame(
        dict(player_id=["a1", "a2", "b1", "b2"], name=["A1", "A2", "B1", "B2"],
             team_id=["A", "A", "B", "B"], team=["A", "A", "B", "B"], jersey=[1, 2, 3, 4],
             gk=[False, False, False, False])
    )
    xy = np.zeros((T, 4, 2), dtype=np.float32)
    xy[:, 1] = (10, 10)
    xy[:, 2, 0] = np.maximum(12 - 2.0 * t, 1.0)  # closes in at 2 m/s, stops at 1 m
    xy[:, 3] = (-20, 0)
    frames = pd.DataFrame(dict(t=t, period=1, ball_x=0.3, ball_y=0.0, owner="A", alive=True))
    events = pd.DataFrame(dict(t=[7.0], period=[1], team_id=["B"], type=["pass"], player_id=["b1"]))
    return dict(frames=frames, xy=xy, players=players, events=events)


def test_single_press_onset_with_label():
    p = detect_presses(synthetic_match())
    assert len(p) == 1
    row = p.iloc[0]
    assert row.presser == 2 and row.carrier == 0
    assert 3.5 <= row.t <= 4.0  # enters 4.6 m at t = 3.7 s
    assert bool(row.label)  # B passes at 7 s, within 5 s


def test_ghost_position_is_clipped_to_pitch():
    xy = np.array([[50.0, 30.0], [52.0, 33.0], [0.0, 0.0]])
    mask = np.array([True, True, False])
    coef = np.array([[10.0, 10.0], [0.0, 0.0], [0.0, 0.0]])
    pos = ghost_position(coef, xy, mask, 0, np.array([0.0, 0.0]))
    assert pos[0] <= 52.5 and pos[1] <= 34.0
