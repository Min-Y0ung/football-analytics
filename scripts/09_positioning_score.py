"""Step 9. Defensive-positioning score: defensive OBSO over the opponent's whole attack.

Every STEP frames (1 s) where the ball is alive and owned, the team without the ball is
the defending team (oriented so it defends the goal at -52.5).  For each of its outfield
players j, ghost = linear ghost (ordinary position given team shape and ball).
danger(S) = sum_r T(r) C_att(r) S(r):
C_att(r) = logistic(s (d_def(r) - d_att(r))), T ~ Gauss(ball, TS) * C_att^ALPHA, S = location xG.
s, TS, ALPHA: the paper values (Spearman 2018, default) or the DFL fit of step 8.
Credits: one-at-a-time v({j}) - v({}) and Shapley over PERMS random orders, where v(S) is
the danger with the players in S moved to their ghosts.  The score uses Shapley.

python scripts/09_positioning_score.py [--workers 6] [--params paper|fitted]
    -> results/positioning/<params>/<match>.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.credit import minutes_played  # noqa: E402
from opress.dfl import attack_dir  # noqa: E402
from opress.ghosts import LinearGhost  # noqa: E402
from opress.obso import GRID, S_GRID  # noqa: E402
from opress.paths import OBSO_PARAMS, RESULTS  # noqa: E402
from opress.pff import load_match, match_ids  # noqa: E402
from opress.zones import LINE, positions  # noqa: E402

OUT = RESULTS / "positioning"
STEP = 5
PERMS = 16
S_, TS, ALPHA, SUB = (np.pi / np.sqrt(3) / 0.45) / 5.0, 14.0, 1.04, OBSO_PARAMS  # Spearman 2018


def set_params(name):
    global S_, TS, ALPHA, SUB
    SUB = name
    if name == "fitted":
        P = json.loads((OUT / "obso_params.json").read_text())
        S_, TS, ALPHA = P["s_hat"], P["trans_sigma_hat"], P["alpha_hat"]


class _P:  # what LinearGhost.position needs
    def __init__(self, period):
        self.period = period


def dist(pos):
    return np.linalg.norm(GRID[None] - pos[:, None], axis=-1)


def value(datt, ddef, gauss):
    c = 1 / (1 + np.exp(-S_ * (ddef - datt)))
    g = gauss * c**ALPHA
    return float((g / g.sum() * c * S_GRID).sum())


def run(job):
    mid, params = job
    set_params(params)
    path = OUT / SUB / f"{mid}.pkl"
    if path.exists():
        return mid, "cached"
    m = load_match(mid)
    fr, xy, pl = m["frames"], m["xy"], m["players"]
    team = pl.team_id.astype(str).to_numpy()
    gk = pl.gk.to_numpy()
    dirs = {(str(k[0]), k[1]): v for k, v in attack_dir(m).items()}
    gh = LinearGhost(m)
    rng = np.random.default_rng(int(mid))
    alive, owner, per = fr.alive.to_numpy(), fr.owner.to_numpy(), fr.period.to_numpy()
    rows, frows = [], []
    for k in range(0, len(fr), STEP):
        if not alive[k] or owner[k] is None or per[k] not in (1, 2):
            continue
        att_team = str(owner[k])
        dfn_team = [t for t in np.unique(team) if t != att_team]
        if len(dfn_team) != 1:
            continue
        dfn_team = dfn_team[0]
        d = dirs[(dfn_team, per[k])]
        pos = xy[k] * d
        ball = np.array([fr.ball_x.iat[k], fr.ball_y.iat[k]]) * d
        if np.isnan(ball[0]):
            continue
        on = ~np.isnan(pos[:, 0])
        att = np.where(on & (team == att_team))[0]
        dfn = np.where(on & (team == dfn_team))[0]
        if len(att) < 7 or len(dfn) < 7:
            continue
        mates = on & (team == dfn_team) & ~gk
        js, gpos = [], []
        p = _P(per[k])
        for j in np.where(mates)[0]:
            g = gh.position(p, j, pos, mates.copy(), ball)
            if g is not None:
                js.append(j)
                gpos.append(g)
        if not js:
            continue
        datt = dist(pos[att]).min(0)
        Dreal = dist(pos[dfn])
        Dghost = dist(np.array(gpos))
        row_of = {j: int(np.where(dfn == j)[0][0]) for j in js}
        gauss = np.exp(-((GRID - ball) ** 2).sum(1) / (2 * TS**2))
        v0 = value(datt, Dreal.min(0), gauss)
        single = []
        for i, j in enumerate(js):
            D2 = Dreal.copy()
            D2[row_of[j]] = Dghost[i]
            single.append(value(datt, D2.min(0), gauss) - v0)
        shap = np.zeros(len(js))
        for _ in range(PERMS):
            D2 = Dreal.copy()
            prev = v0
            for i in rng.permutation(len(js)):
                D2[row_of[js[i]]] = Dghost[i]
                cur = value(datt, D2.min(0), gauss)
                shap[i] += cur - prev
                prev = cur
        shap /= PERMS
        frows.append((k, float(fr.t.iat[k]), int(per[k]), dfn_team, v0, float(ball[0]), float(ball[1])))
        for i, j in enumerate(js):
            rows.append((k, j, single[i], shap[i]))
    c = pd.DataFrame(rows, columns=["frame", "player", "obso_single", "obso_shap"])
    f = pd.DataFrame(frows, columns=["frame", "t", "period", "def_team", "danger", "ball_x", "ball_y"])
    mins = minutes_played(m)
    pos_ = positions(mid)
    c["match_id"] = mid
    c["player_id"] = pl.player_id.iloc[c.player].astype(str).values
    c["name"] = pl.name.iloc[c.player].values
    c["team"] = pl.team.iloc[c.player].values
    c["minutes"] = mins[c.player]
    c["line"] = pl.player_id.iloc[c.player].map(pos_).map(LINE).fillna("MID").values
    c["ball_x"] = c.frame.map(f.set_index("frame").ball_x)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"credits": c, "frames": f.assign(match_id=mid)}))
    return mid, f"{len(f)} frames, {len(c)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--params", choices=["paper", "fitted"], default=OBSO_PARAMS)
    a = ap.parse_args()
    jobs = [(mid, a.params) for mid in (a.only or match_ids())]
    with Pool(a.workers) as pool:
        for mid, msg in pool.imap_unordered(run, jobs):
            print(mid, msg, flush=True)


if __name__ == "__main__":
    main()
