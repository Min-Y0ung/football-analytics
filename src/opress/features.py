"""Features shared by StatsBomb 360 freeze frames and tracking frames.

A frame is given in the pressing team's orientation (it attacks +x, defends the
goal at x = -52.5):
  press_xy : (2,) presser location
  mates    : (n, 2) other pressing-team outfield players (presser excluded)
  opps     : (m, 2) players of the team in possession (keeper excluded)

"base"  = exPress default (startlocation + closest players: x, y, distance).
"lanes" = base + passing-lane features (extension B).
"""
from __future__ import annotations

import numpy as np

K = 5
LANE_WIDTH = 2.0  # m, a defender this close to the pass line blocks it
RECEIVER_RANGE = 35.0  # m from the carrier
OWN_GOAL = np.array([-52.5, 0.0])
# Only players within RADIUS of the presser are used, in both data sources, so that
# 360 freeze frames (camera view only) and full tracking look alike.
RADIUS: float | None = 30.0


def _closest(points: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    out = np.full(k * 3, np.nan)
    if len(points) == 0:
        return out
    d = np.hypot(*(points - ref).T)
    order = np.argsort(d)[:k]
    for i, j in enumerate(order):
        out[i * 3 : i * 3 + 3] = (points[j, 0], points[j, 1], d[j])
    return out


def base_features(press_xy, mates, opps) -> np.ndarray:
    return np.concatenate([press_xy, _closest(mates, press_xy, K), _closest(opps, press_xy, K)])


def lane_blocked(carrier: np.ndarray, receivers: np.ndarray, blockers: np.ndarray) -> np.ndarray:
    """bool[len(receivers)]: is some blocker within LANE_WIDTH of the segment interior?"""
    if len(receivers) == 0:
        return np.zeros(0, dtype=bool)
    if len(blockers) == 0:
        return np.zeros(len(receivers), dtype=bool)
    seg = receivers - carrier  # (r, 2)
    seg_len2 = (seg**2).sum(1).clip(1e-6)
    rel = blockers[None, :, :] - carrier[None, None, :]  # (1, b, 2)
    t = (rel * seg[:, None, :]).sum(2) / seg_len2[:, None]  # (r, b)
    proj = carrier + t[..., None] * seg[:, None, :]
    dist = np.hypot(*(blockers[None] - proj).transpose(2, 0, 1))
    inside = (t > 0.05) & (t < 0.95)
    return ((dist < LANE_WIDTH) & inside).any(1)


LANE_NAMES = [
    "n_receivers",
    "n_open",
    "frac_open",
    "nearest_open_dist",
    "best_open_progress",
    "n_press_10m",
    "n_support_10m",
    "carrier_goal_dist",
    "carrier_touchline_dist",
    "presser_carrier_dist",
    "second_presser_dist",
    "n_open_short",
    "n_open_forward",
    "n_marked",
    "best_open_free_space",
]
MARK_RADIUS = 3.0


def lane_features(press_xy, mates, opps) -> np.ndarray:
    out = np.full(len(LANE_NAMES), np.nan)
    if len(opps) == 0:
        return out
    d_press = np.hypot(*(opps - press_xy).T)
    c = int(np.argmin(d_press))
    carrier = opps[c]
    others = np.delete(opps, c, axis=0)
    dist_c = np.hypot(*(others - carrier).T) if len(others) else np.zeros(0)
    receivers = others[dist_c <= RECEIVER_RANGE]
    blockers = np.vstack([press_xy[None], mates]) if len(mates) else press_xy[None]
    blocked = lane_blocked(carrier, receivers, blockers)
    open_r = receivers[~blocked]
    n = len(receivers)
    out[0] = n
    out[1] = len(open_r)
    out[2] = len(open_r) / n if n else np.nan
    if len(open_r):
        out[3] = np.hypot(*(open_r - carrier).T).min()
        # progress of the team in possession = towards the pressing team's goal (-x)
        out[4] = (carrier[0] - open_r[:, 0]).max()
    out[5] = (np.hypot(*(blockers - carrier).T) <= 10).sum()
    out[6] = (dist_c <= 10).sum() if len(others) else 0
    out[7] = np.hypot(*(carrier - OWN_GOAL))
    out[8] = 34.0 - abs(carrier[1])
    out[9] = np.hypot(*(carrier - press_xy))
    if len(mates):
        out[10] = np.hypot(*(mates - carrier).T).min()
    if n:
        d_rc = np.hypot(*(receivers - carrier).T)
        progress = carrier[0] - receivers[:, 0]
        # how free each receiver is: distance to the nearest pressing-side player
        free = np.hypot(*(receivers[:, None, :] - blockers[None]).transpose(2, 0, 1)).min(1)
        out[11] = (~blocked & (d_rc <= 15)).sum()
        out[12] = (~blocked & (progress > 5)).sum()
        out[13] = (free <= MARK_RADIUS).sum()
        if (~blocked).any():
            out[14] = free[~blocked].max()
    return out


def base_names() -> list[str]:
    names = ["press_x", "press_y"]
    for side in ("mate", "opp"):
        for k in range(1, K + 1):
            names += [f"{side}{k}_x", f"{side}{k}_y", f"{side}{k}_d"]
    return names


def featurize(press_xy, mates, opps, kind: str = "base") -> np.ndarray:
    press_xy = np.asarray(press_xy, float)
    mates = np.asarray(mates, float).reshape(-1, 2)
    opps = np.asarray(opps, float).reshape(-1, 2)
    if RADIUS is not None:
        mates = mates[np.hypot(*(mates - press_xy).T) <= RADIUS]
        opps = opps[np.hypot(*(opps - press_xy).T) <= RADIUS]
    f = base_features(press_xy, mates, opps)
    if kind == "lanes":
        f = np.concatenate([f, lane_features(press_xy, mates, opps)])
    elif kind == "lanes_soft":
        f = np.concatenate([f, lane_features_soft(press_xy, mates, opps)])
    return f


def names(kind: str = "base") -> list[str]:
    return base_names() + (LANE_NAMES if kind in ("lanes", "lanes_soft") else [])


# --- soft passing lanes -------------------------------------------------------
# The hard version flips a lane between open and blocked when a defender crosses
# the 2 m line, so moving one defender by 1 m can change the feature by a whole
# lane.  For counterfactual credit that makes the xP difference jumpy.  Here every
# threshold is a logistic ramp (scale SOFT m) and "open" is a probability.
SOFT = 0.75


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def lane_open_prob(carrier, receivers, blockers) -> np.ndarray:
    if len(receivers) == 0:
        return np.zeros(0)
    if len(blockers) == 0:
        return np.ones(len(receivers))
    seg = receivers - carrier
    seg_len2 = (seg**2).sum(1).clip(1e-6)
    rel = blockers[None, :, :] - carrier[None, None, :]
    t = (rel * seg[:, None, :]).sum(2) / seg_len2[:, None]
    proj = carrier + t.clip(0, 1)[..., None] * seg[:, None, :]
    dist = np.hypot(*(blockers[None] - proj).transpose(2, 0, 1))
    along = _sig((t - 0.05) / 0.05) * _sig((0.95 - t) / 0.05)
    block = _sig((LANE_WIDTH - dist) / SOFT) * along  # (r, b)
    return np.prod(1 - block, axis=1)


def lane_features_soft(press_xy, mates, opps) -> np.ndarray:
    out = np.full(len(LANE_NAMES), np.nan)
    if len(opps) == 0:
        return out
    d_press = np.hypot(*(opps - press_xy).T)
    c = int(np.argmin(d_press))
    carrier = opps[c]
    others = np.delete(opps, c, axis=0)
    dist_c = np.hypot(*(others - carrier).T) if len(others) else np.zeros(0)
    w_range = _sig((RECEIVER_RANGE - dist_c) / SOFT * 2)
    blockers = np.vstack([press_xy[None], mates]) if len(mates) else press_xy[None]
    o = lane_open_prob(carrier, others, blockers) * w_range if len(others) else np.zeros(0)
    n = w_range.sum()
    out[0] = n
    out[1] = o.sum()
    out[2] = o.sum() / n if n > 1e-6 else np.nan
    d_bc = np.hypot(*(blockers - carrier).T)
    out[5] = _sig((10 - d_bc) / SOFT).sum()
    out[6] = _sig((10 - dist_c) / SOFT).sum() if len(others) else 0.0
    out[7] = np.hypot(*(carrier - OWN_GOAL))
    out[8] = 34.0 - abs(carrier[1])
    out[9] = np.hypot(*(carrier - press_xy))
    if len(mates):
        out[10] = np.hypot(*(mates - carrier).T).min()
    if len(others):
        progress = carrier[0] - others[:, 0]
        free = np.hypot(*(others[:, None, :] - blockers[None]).transpose(2, 0, 1)).min(1)
        closed = 1 - o
        out[3] = (dist_c + 20 * closed).min()
        out[4] = (progress - 20 * closed).max()
        out[11] = (o * _sig((15 - dist_c) / SOFT)).sum()
        out[12] = (o * _sig((progress - 5) / SOFT)).sum()
        out[13] = (w_range * _sig((MARK_RADIUS - free) / SOFT)).sum()
        out[14] = (free - 10 * closed).max()
    return out
