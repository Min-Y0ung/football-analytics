import numpy as np


def test_xg_grid_decreases_with_distance():
    from opress import obso

    def s_at(x, y):
        return obso.S_GRID[np.argmin(np.hypot(*(obso.GRID - np.array([x, y])).T))]

    assert s_at(-47, 0) > s_at(-41.5, 0) > s_at(-27.5, 0) > s_at(0, 0)


def test_marking_a_free_attacker_lowers_danger():
    from opress import obso

    att = np.array([[-36.0, 0.0], [-30.0, 10.0]])
    ball = att[0]
    far = np.array([[-48.0, 5.0], [-48.0, -5.0]])
    close = np.array([[-38.0, 0.5], [-48.0, -5.0]])
    assert obso.danger(att, close, ball) < obso.danger(att, far, ball)
    base, alt = obso.danger_swaps(att, close, ball, [(0, (-48.0, 5.0))])
    assert alt[0] > base  # moving the marker away raises danger -> positive credit


def test_marking_pairs_follow_the_closest_attacker():
    import pandas as pd
    from opress.dfl import HZ
    from opress.marking import pairs

    T = 5 * HZ
    players = pd.DataFrame({"team_id": ["D", "D", "A", "A"], "gk": [False] * 4})
    xy = np.zeros((T, 4, 2), dtype=float)
    xy[:, 2] = [0.0, 0.0]
    xy[:, 3] = [20.0, 0.0]
    xy[:, 0] = [1.0, 0.0]    # tight on attacker 2
    xy[:, 1] = [20.0, 15.0]  # 15 m from attacker 3: not marking
    frames = pd.DataFrame({"period": [1] * T})
    m = {"frames": frames, "xy": xy, "players": players}
    assert pairs(m, T - 1, "D") == {0: 2}
