"""Man-marking assignments and the man-marking ghost.

Marking pair: over the window [t - 4 s, t - 2 s], match defenders to attackers with
the Hungarian algorithm on the mean distance; keep a pair when the mean distance is
<= MARK_MEAN m and the largest distance <= MARK_MAX m.  The window ends 2 s before t
on purpose: a defender's job is read from before the action, so a defender who then
loses his man is still compared with an ordinary marker of that man (and penalised),
instead of being re-labelled as zonal.

Ordinary marker: from every marking pair in the other PFF matches (sampled each
second), the offset defender - attacker at t, in the defending team's orientation.
The ghost of a marking defender is attacker(t) + the median offset of the K most
similar pairs, matched on attacker position at t, attacker movement over the last
2 s (e.g. a striker dropping deep) and ball position at t.

Defenders without a pair keep the zonal (linear) ghost.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import NearestNeighbors

from .dfl import HZ, attack_dir

MARK_MEAN, MARK_MAX = 5.0, 7.0
WIN = (4 * HZ, 2 * HZ)  # frames before t: window start, window end
K = 50
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "marking_db.pkl"
FEAT_SCALE = np.array([1.0, 1.0, 1.5, 1.5, 0.5, 0.5])  # attacker xy, attacker move, ball xy


def pairs(m: dict, k: int, defending_team) -> dict:
    """{defender index: attacker index} for the defending team at frame k (raw indices)."""
    fr, xy, pl = m["frames"], m["xy"], m["players"]
    a, b = k - WIN[0], k - WIN[1]
    if a < 0 or (fr.period.iloc[a:b + 1] != fr.period.iat[k]).any():
        return {}
    w = xy[a:b + 1]
    D = np.where(((pl.team_id == defending_team) & ~pl.gk).to_numpy())[0]
    A = np.where(((pl.team_id != defending_team) & ~pl.gk).to_numpy())[0]
    D = D[~np.isnan(w[:, D, 0]).any(0)]
    A = A[~np.isnan(w[:, A, 0]).any(0)]
    if len(D) == 0 or len(A) == 0:
        return {}
    d = np.linalg.norm(w[:, D, None, :] - w[:, None, A, :], axis=-1)
    mean = d.mean(0)
    r, c = linear_sum_assignment(mean)
    ok = (mean[r, c] <= MARK_MEAN) & (d.max(0)[r, c] <= MARK_MAX)
    return {int(D[i]): int(A[j]) for i, j in zip(r[ok], c[ok])}


def _features(att_now, att_before, ball):
    return np.concatenate([att_now, att_now - att_before, ball]) * FEAT_SCALE


def build_db(match_ids, loader) -> dict:
    """Offsets of ordinary markers, sampled every second in every match."""
    feats, offs, mids = [], [], []
    for mi, mid in enumerate(match_ids):
        m = loader(mid)
        fr, xy = m["frames"], m["xy"]
        dirs = attack_dir(m)
        ball = fr[["ball_x", "ball_y"]].to_numpy()
        for k in range(WIN[0], len(fr), HZ):
            own = fr.owner.iat[k]
            if not fr.alive.iat[k] or own is None or np.isnan(ball[k, 0]):
                continue
            dteam = [t for t in m["players"].team_id.unique() if t != own]
            if not dteam:
                continue
            dteam = dteam[0]
            d = dirs[(dteam, fr.period.iat[k])]
            for j, a in pairs(m, k, dteam).items():
                if np.isnan(xy[k, j, 0]) or np.isnan(xy[k, a, 0]):
                    continue
                feats.append(_features(xy[k, a] * d, xy[k - WIN[1], a] * d, ball[k] * d))
                offs.append((xy[k, j] - xy[k, a]) * d)
                mids.append(mi)
    db = {"feats": np.array(feats), "offs": np.array(offs), "match": np.array(mids),
          "match_ids": list(match_ids)}
    DB_PATH.write_bytes(pickle.dumps(db))
    return db


def load_db() -> dict:
    """Marker database over the 64 PFF matches, built once and cached in data/."""
    if not DB_PATH.exists():
        from .pff import load_match, match_ids

        return build_db(match_ids(), load_match)
    return pickle.loads(DB_PATH.read_bytes())


class ManGhost:
    """Man-marking ghost for defenders who were marking 2 s earlier; zonal ghost otherwise."""

    name = "man"

    def __init__(self, m, db=None, fallback=None):
        from .ghosts import LinearGhost

        self.m = m
        self.db = db if db is not None else load_db()
        self.fallback = fallback or LinearGhost(m)
        self.dirs = attack_dir(m)
        mid = m["match_id"]
        self.exclude = self.db["match_ids"].index(mid) if mid in self.db["match_ids"] else -1
        self.nn = NearestNeighbors(n_neighbors=K * 3).fit(self.db["feats"])
        self._pairs = {}
        self.mode = {}  # (frame, j) -> "man" / "zonal"

    def position(self, p, j, xy, team_mask, ball):
        key = int(p.frame)
        if key not in self._pairs:
            self._pairs[key] = pairs(self.m, key, p.team_id)
        a = self._pairs[key].get(j)
        if a is None or np.isnan(xy[a, 0]):
            self.mode[(key, j)] = "zonal"
            return self.fallback.position(p, j, xy, team_mask, ball)
        d = self.dirs[(p.team_id, p.period)]
        before = self.m["xy"][key - WIN[1], a] * d
        if np.isnan(before[0]):
            before = xy[a]
        f = _features(xy[a], before, ball)
        _, nb = self.nn.kneighbors(f[None])
        nb = nb[0]
        nb = nb[self.db["match"][nb] != self.exclude][:K]
        self.mode[(key, j)] = "man"
        g = xy[a] + np.median(self.db["offs"][nb], axis=0)
        return np.clip(g, [-52.5, -34.0], [52.5, 34.0])
