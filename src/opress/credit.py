"""Off-ball defender credit inside presses (extension A).

credit_j = xP(actual frame) - xP(frame with defender j moved to its ghost position)
Positive: j's real position made the press more likely to win the ball back
than an ordinary position would have.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dfl import attack_dir
from .features import featurize
from .press import oriented_frame


def press_rows(m: dict, presses: pd.DataFrame, kind: str, ghost=None, samples: int = 0,
               sigma: float = 0.0, seed: int = 0):
    """Actual and counterfactual feature rows.

    ghost: an object from ghosts.py (default: the linear ghost of press.fit_ghosts).
    samples/sigma: smoothed credit.  j is jittered by N(0, sigma^2 I) `samples` times
    around both its real and its ghost position, with the same draws on both sides, and
    the credit becomes mean xP(real + e) - mean xP(ghost + e).  The tree model is a step
    function of positions, so a 1 m move can flip a split; smoothing averages that out.
    Returns X_actual (n_press, f), X_cf (n_cf, f), cf_index DataFrame [press, player],
    and with samples > 0 also X_real_jit and X_cf_jit (n_cf * samples, f).
    """
    if samples:
        return _press_rows_smoothed(m, presses, kind, ghost, samples, sigma, seed)
    dirs = attack_dir(m)
    if ghost is None:
        from .ghosts import LinearGhost

        ghost = LinearGhost(m)
    fr = m["frames"]
    Xa, Xc, idx = [], [], []
    for i, p in enumerate(presses.itertuples()):
        d = dirs[(p.team_id, p.period)]
        xy, mates, opps = oriented_frame(m, p.frame, p.team_id, d)
        ball = np.array([fr.ball_x.iat[p.frame], fr.ball_y.iat[p.frame]]) * d
        team_mask = mates.copy()
        mates[p.presser] = False
        press_xy = xy[p.presser]
        Xa.append(featurize(press_xy, xy[mates], xy[opps], kind))
        for j in np.where(mates)[0]:
            g = ghost.position(p, j, xy, team_mask, ball)
            if g is None:
                continue
            xy_cf = xy.copy()
            xy_cf[j] = g
            Xc.append(featurize(press_xy, xy_cf[mates], xy[opps], kind))
            gx, gy = xy_cf[j] * d  # back to raw pitch coordinates
            idx.append((i, j, gx, gy))
    return np.vstack(Xa), np.vstack(Xc), pd.DataFrame(idx, columns=["press", "player", "ghost_x", "ghost_y"])


def _press_rows_smoothed(m, presses, kind, ghost, S, sigma, seed):
    from .ghosts import PITCH

    rng = np.random.default_rng(seed)
    dirs = attack_dir(m)
    fr = m["frames"]
    Xa, Xc, Xr, Xg, idx = [], [], [], [], []
    for i, p in enumerate(presses.itertuples()):
        d = dirs[(p.team_id, p.period)]
        xy, mates, opps = oriented_frame(m, p.frame, p.team_id, d)
        ball = np.array([fr.ball_x.iat[p.frame], fr.ball_y.iat[p.frame]]) * d
        team_mask = mates.copy()
        mates[p.presser] = False
        press_xy = xy[p.presser]
        Xa.append(featurize(press_xy, xy[mates], xy[opps], kind))
        for j in np.where(mates)[0]:
            g = ghost.position(p, j, xy, team_mask, ball)
            if g is None:
                continue
            xy_cf = xy.copy()
            xy_cf[j] = g
            Xc.append(featurize(press_xy, xy_cf[mates], xy[opps], kind))
            eps = rng.normal(0, sigma, (S, 2))
            for e in eps:
                xr = xy.copy()
                xr[j] = np.clip(xy[j] + e, *PITCH)
                Xr.append(featurize(press_xy, xr[mates], xy[opps], kind))
                xr[j] = np.clip(g + e, *PITCH)
                Xg.append(featurize(press_xy, xr[mates], xy[opps], kind))
            gx, gy = g * d
            idx.append((i, j, gx, gy))
    return (np.vstack(Xa), np.vstack(Xc), pd.DataFrame(idx, columns=["press", "player", "ghost_x", "ghost_y"]),
            np.vstack(Xr), np.vstack(Xg))


def credits(models, rows):
    """Average xP and credit over an ensemble of models (e.g. seeds)."""
    Xa, Xc, idx = rows[:3]
    pa = np.mean([mdl.predict_proba(Xa)[:, 1] for mdl in models], axis=0)
    pc = np.mean([mdl.predict_proba(Xc)[:, 1] for mdl in models], axis=0)
    idx = idx.copy()
    idx["xp_actual"] = pa[idx.press]
    idx["xp_cf"] = pc
    idx["credit"] = idx.xp_actual - idx.xp_cf
    if len(rows) == 5:
        Xr, Xg = rows[3], rows[4]
        S = len(Xr) // len(idx)
        pr = np.mean([mdl.predict_proba(Xr)[:, 1] for mdl in models], axis=0).reshape(-1, S).mean(1)
        pg = np.mean([mdl.predict_proba(Xg)[:, 1] for mdl in models], axis=0).reshape(-1, S).mean(1)
        idx["credit_point"] = idx.credit
        idx["credit"] = pr - pg
    return pa, idx


def minutes_played(m) -> np.ndarray:
    on = ~np.isnan(m["xy"][:, :, 0])
    from .dfl import HZ

    return on.sum(0) / HZ / 60.0
