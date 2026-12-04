"""Press detection, labels and off-ball counterfactuals on DFL tracking.

Press (StatsBomb-like): a defender within PRESS_RADIUS of the ball carrier and
closing in at >= CLOSING_SPEED.  One press per defender per COOLDOWN seconds.
Label (exPress): the pressing team makes a possession action (pass, shot, ball
action, recovery) within 5 s.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dfl import HZ, attack_dir

CARRIER_RADIUS = 2.0
PRESS_RADIUS = 4.6  # ~5 yards, as in the StatsBomb pressure definition
CLOSING_SPEED = 1.0  # m/s
COOLDOWN = 3.0  # s
STABLE = 1.0  # s the team must already have the ball (skip loose-ball scrambles)
HORIZON = 5.0  # s
POSSESSION_EVENTS = {"pass", "shot", "OtherBallAction", "recovery"}


def detect_presses(m: dict) -> pd.DataFrame:
    fr, xy, pl = m["frames"], m["xy"], m["players"]
    team = pl.team_id.to_numpy()
    gk = pl.gk.to_numpy()
    ball = fr[["ball_x", "ball_y"]].to_numpy()
    lag = int(0.4 * HZ)
    stable = int(STABLE * HZ)
    owner = fr.owner.to_numpy()
    alive = fr.alive.to_numpy()
    last = {}
    rows = []
    for k in range(lag, len(fr)):
        if not fr.alive.iat[k] or fr.owner.iat[k] is None or fr.period.iat[k] != fr.period.iat[k - lag]:
            continue
        if k < stable or (owner[k - stable : k] != owner[k]).any() or not alive[k - stable : k].all():
            continue
        att = np.where((team == fr.owner.iat[k]) & ~np.isnan(xy[k, :, 0]))[0]
        if len(att) == 0 or np.isnan(ball[k, 0]):
            continue
        db = np.hypot(*(xy[k, att] - ball[k]).T)
        if db.min() > CARRIER_RADIUS:
            continue
        c = att[np.argmin(db)]
        dfn = np.where((team != fr.owner.iat[k]) & ~gk & ~np.isnan(xy[k, :, 0]))[0]
        d_now = np.hypot(*(xy[k, dfn] - xy[k, c]).T)
        d_before = np.hypot(*(xy[k - lag, dfn] - xy[k - lag, c]).T)
        closing = (d_before - d_now) / (lag / HZ)
        for j, dn, cs, d_b in zip(dfn, d_now, closing, d_before):
            # onset: the defender enters the press radius while closing in
            if dn <= PRESS_RADIUS and cs >= CLOSING_SPEED and d_b > PRESS_RADIUS:
                t = fr.t.iat[k]
                key = (j, fr.period.iat[k])
                if key in last and t - last[key] < COOLDOWN:
                    continue
                last[key] = t
                rows.append(dict(frame=k, period=fr.period.iat[k], t=t, team_id=team[j],
                                 presser=j, carrier=c))
    presses = pd.DataFrame(rows)
    presses["label"] = _labels(m, presses)
    return presses


def _labels(m, presses) -> np.ndarray:
    ev = m["events"]
    ev = ev[ev.type.isin(POSSESSION_EVENTS)]
    out = np.zeros(len(presses), dtype=bool)
    for i, p in enumerate(presses.itertuples()):
        w = ev[(ev.period == p.period) & (ev.t > p.t) & (ev.t <= p.t + HORIZON)]
        out[i] = (w.team_id == p.team_id).any()
    return out


def oriented_frame(m, k, press_team, direction):
    """(xy oriented so press_team attacks +x, mask of pressing-side outfielders, mask of opponents)."""
    pl = m["players"]
    xy = m["xy"][k] * direction
    on = ~np.isnan(xy[:, 0])
    mates = on & (pl.team_id == press_team).to_numpy() & ~pl.gk.to_numpy()
    opps = on & (pl.team_id != press_team).to_numpy() & ~pl.gk.to_numpy()
    return xy, mates, opps


def fit_ghosts(m: dict) -> dict:
    """Typical defensive position per player and period.

    pos_j = centroid(team outfield without j) + a_j + B_j @ ball, fitted by least
    squares on frames where j's team is out of possession (oriented).  This is
    the 'ordinary' position used as counterfactual.
    """
    fr, xy, pl = m["frames"], m["xy"], m["players"]
    dirs = attack_dir(m)
    ghosts = {}
    for per in fr.period.unique():
        for team_id in pl.team_id.unique():
            idx = np.where((fr.period == per).to_numpy() & fr.alive.to_numpy()
                           & (fr.owner != team_id).to_numpy() & fr.owner.notna().to_numpy())[0]
            d = dirs[(team_id, per)]
            out_cols = np.where(((pl.team_id == team_id) & ~pl.gk).to_numpy())[0]
            P = xy[idx][:, out_cols] * d  # (n, p, 2)
            ball = fr[["ball_x", "ball_y"]].to_numpy()[idx] * d
            for jj, j in enumerate(out_cols):
                ok = ~np.isnan(P[:, jj, 0]) & ~np.isnan(ball[:, 0])
                if ok.sum() < 200:
                    continue
                others = np.delete(P[ok], jj, axis=1)
                cen = np.nanmean(others, axis=1)
                X = np.column_stack([np.ones(ok.sum()), ball[ok]])
                Y = P[ok, jj] - cen
                coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
                ghosts[(j, per)] = coef  # (3, 2)
    return ghosts


def ghost_position(coef, xy_oriented, team_mask, j, ball_oriented):
    others = team_mask.copy()
    others[j] = False
    cen = xy_oriented[others].mean(0)
    pos = cen + np.array([1.0, *ball_oriented]) @ coef
    return np.clip(pos, [-52.5, -34.0], [52.5, 34.0])
