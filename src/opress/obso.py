"""Defensive OBSO (Spearman 2018, turned around) on a pitch grid.

Frames are in the pressing (defending) team's orientation: it attacks +x and defends
the goal at (-52.5, 0).  The team in possession attacks that goal.

danger = sum_r  T(r) * C_att(r) * S(r)
  C_att(r)  pitch control of the team in possession.  Arrival time of player i at r:
            REACTION + |r - p_i| / VMAX (positions only, no velocities).  Control
            follows the logistic of the arrival-time difference between the fastest
            attacker and the fastest defender, scale SIGMA * sqrt(3) / pi (the
            simplified form of Spearman's time-to-intercept model).
  T(r)      where the next on-ball event happens: Gaussian around the ball
            (TRANS_SIGMA m) times C_att(r)^ALPHA, normalised (Spearman's transition
            model).
  S(r)      probability that possession at r becomes a goal, the xG of a shot from r
            (logistic on distance and angle, fitted on the PFF shots; zones.shots).

A defender's credit = danger(defender at ghost) - danger(actual): the expected goals
his real position took away compared with an ordinary position.
"""
from __future__ import annotations

import numpy as np

REACTION = 0.7
VMAX = 5.0
SIGMA = 0.45
TRANS_SIGMA = 14.0
ALPHA = 1.04
GOAL = np.array([-52.5, 0.0])

nx, ny = 42, 28  # 2.5 m cells
gx = np.linspace(-52.5 + 1.25, 52.5 - 1.25, nx)
gy = np.linspace(-34 + 1.21, 34 - 1.21, ny)
GRID = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)  # (nx*ny, 2)


def xg_coef():
    """Fit the location xG on PFF shots once and cache the coefficients."""
    import pickle
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data" / "xg_location_v2.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from sklearn.linear_model import LogisticRegression

    from .zones import shots

    s = shots()
    # distance and goal angle only: monotone in distance, so long range does not blow up
    X = np.column_stack([s.dist, s.angle])
    lr = LogisticRegression().fit(X, s.goal)
    coef = (lr.coef_[0], lr.intercept_[0])
    path.write_bytes(pickle.dumps(coef))
    return coef


def score_grid() -> np.ndarray:
    w, b = xg_coef()
    d = np.hypot(*(GRID - GOAL).T)
    gxd = GRID[:, 0] - GOAL[0]
    angle = np.abs(np.arctan2(7.32 * gxd, gxd**2 + GRID[:, 1] ** 2 - (7.32 / 2) ** 2))
    z = np.column_stack([d, angle]) @ w + b
    return 1 / (1 + np.exp(-z))


S_GRID = score_grid()


def arrival(pos: np.ndarray) -> np.ndarray:
    """(n, 2) positions -> (n, cells) arrival times."""
    if len(pos) == 0:
        return np.full((0, len(GRID)), np.inf)
    return REACTION + np.linalg.norm(GRID[None] - pos[:, None], axis=-1) / VMAX


def control_att(att_t_min: np.ndarray, def_t_min: np.ndarray) -> np.ndarray:
    k = np.pi / np.sqrt(3) / SIGMA
    return 1 / (1 + np.exp(-k * (def_t_min - att_t_min)))


def danger(att: np.ndarray, dfn: np.ndarray, ball: np.ndarray) -> float:
    a = arrival(att).min(0)
    d = arrival(dfn).min(0)
    c = control_att(a, d)
    g = np.exp(-((GRID - ball) ** 2).sum(1) / (2 * TRANS_SIGMA**2)) * c**ALPHA
    t = g / g.sum()
    return float((t * c * S_GRID).sum())


def danger_swaps(att, dfn, ball, swaps) -> tuple[float, np.ndarray]:
    """Danger for the actual frame and for each (defender row, ghost xy) in swaps."""
    A = arrival(att).min(0)
    Td = arrival(dfn)  # (nd, cells)
    k = np.pi / np.sqrt(3) / SIGMA
    gauss = np.exp(-((GRID - ball) ** 2).sum(1) / (2 * TRANS_SIGMA**2))

    def value(dmin):
        c = 1 / (1 + np.exp(-k * (dmin - A)))
        g = gauss * c**ALPHA
        return float((g / g.sum() * c * S_GRID).sum())

    base = value(Td.min(0))
    out = np.empty(len(swaps))
    for i, (row, xy) in enumerate(swaps):
        T2 = Td.copy()
        T2[row] = arrival(np.asarray(xy)[None])[0]
        out[i] = value(T2.min(0))
    return base, out
