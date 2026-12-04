"""Step 8. Fit the OBSO pitch-control and transition parameters on DFL (22 players measured).

Pitch control with equal reaction and top speed for everyone reduces to
P(team A controls r) = logistic(s * (d_B(r) - d_A(r))), d = distance of the closest
player (REACTION cancels; s = pi / sqrt(3) / SIGMA / VMAX).  Transition:
T(r) ~ exp(-|r - ball|^2 / 2 TS^2) * C(r)^ALPHA over the 2.5 m grid.

Data: every DFL pass whose next on-ball event (pass, shot, recovery, other ball action)
follows within 0.5-6 s in the same period.  Arrival point = ball position at that
event; the controlling team = its team.  Positions are taken at the pass.
1. s by maximum likelihood of the controlling team at the arrival point.
2. TS, ALPHA by maximum likelihood of the arrival cell.
The paper values (Spearman 2018 as used so far): s = 0.806, TS = 14, ALPHA = 1.04.
Matches are split 5 fit / 2 check to see that the fit generalises.
Result: the fit predicts pass outcomes better but opponent shots on PFF slightly worse
(AUC 0.806 vs 0.811), so the scores keep the paper values (paths.OBSO_PARAMS).

DFL data: Bassek et al. 2025 open tracking, loaded with kloppy (opress.dfl).

python scripts/08_fit_obso.py -> results/positioning/obso_params.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.dfl import MATCH_IDS, load_match  # noqa: E402
from opress.obso import GRID  # noqa: E402
from opress.paths import RESULTS  # noqa: E402

NEXT = {"pass", "shot", "recovery", "OtherBallAction"}
S0, TS0, A0 = (np.pi / np.sqrt(3) / 0.45) / 5.0, 14.0, 1.04


def samples(mid):
    m = load_match(mid)
    fr, xy, pl, ev = m["frames"], m["xy"], m["players"], m["events"]
    team = pl.team_id.to_numpy()
    pid = {p: i for i, p in enumerate(pl.player_id)}
    ev = ev.reset_index(drop=True)
    out = []
    per_t = {p: (np.where(fr.period == p)[0], fr.t.to_numpy()[fr.period == p]) for p in fr.period.unique()}
    for i, e in ev[ev.type == "pass"].iterrows():
        nxt = ev.iloc[i + 1:i + 6]
        nxt = nxt[nxt.type.isin(NEXT) & nxt.team_id.notna()]
        if nxt.empty:
            continue
        n = nxt.iloc[0]
        if n.period != e.period or not (0.5 <= n.t - e.t <= 6):
            continue
        idx, tt = per_t[e.period]
        k0 = idx[np.clip(np.searchsorted(tt, e.t), 0, len(tt) - 1)]
        k1 = idx[np.clip(np.searchsorted(tt, n.t), 0, len(tt) - 1)]
        arr = np.array([fr.ball_x.iat[k1], fr.ball_y.iat[k1]])
        b0 = np.array([fr.ball_x.iat[k0], fr.ball_y.iat[k0]])
        if np.isnan(arr).any() or np.isnan(b0).any() or np.hypot(*(arr - b0)) < 3:
            continue
        on = ~np.isnan(xy[k0, :, 0])
        A = on & (team == e.team_id)
        if e.player_id in pid:
            A[pid[e.player_id]] = False  # the passer cannot receive his own pass
        B = on & (team != e.team_id)
        if not A.any() or not B.any():
            continue
        out.append(dict(A=xy[k0, A], B=xy[k0, B], arr=arr, b0=b0, success=n.team_id == e.team_id, match=mid))
    return out


def dmin(P, pts):
    return np.linalg.norm(pts[None] - P[:, None], axis=-1).min(0)


def main():
    S = [x for mid in MATCH_IDS for x in samples(mid)]
    fit = [x for x in S if x["match"] in MATCH_IDS[:5]]
    chk = [x for x in S if x["match"] in MATCH_IDS[5:]]
    diff = lambda D: np.array([dmin(x["B"], x["arr"][None])[0] - dmin(x["A"], x["arr"][None])[0] for x in D])
    y = lambda D: np.array([x["success"] for x in D])

    def nll_s(s, D):
        z = s * diff(D) * np.where(y(D), 1, -1)
        return np.logaddexp(0, -z).mean()

    s_hat = minimize_scalar(lambda s: nll_s(s, fit), bounds=(0.05, 5), method="bounded").x
    # transition on grid cells
    def prep(D):
        out = []
        for x in D:
            dA, dB = dmin(x["A"], GRID), dmin(x["B"], GRID)
            cell = int(np.argmin(np.hypot(*(GRID - x["arr"]).T)))
            out.append((dB - dA, ((GRID - x["b0"]) ** 2).sum(1), cell))
        return out

    Pf, Pc = prep(fit), prep(chk)

    def nll_t(th, P, s):
        ts, a = th
        if ts <= 1 or a < 0:
            return 1e9
        tot = 0.0
        for dd, r2, cell in P:
            C = 1 / (1 + np.exp(-s * dd))
            lw = -r2 / (2 * ts**2) + a * np.log(C + 1e-12)
            tot -= lw[cell] - np.logaddexp.reduce(lw)
        return tot / len(P)

    th = minimize(nll_t, [TS0, A0], args=(Pf, s_hat), method="Nelder-Mead").x
    res = {"passes_fit": len(fit), "passes_check": len(chk), "success_rate": float(y(S).mean()),
           "s_hat": float(s_hat), "trans_sigma_hat": float(th[0]), "alpha_hat": float(th[1]),
           "sigma_equiv_at_vmax5": float(np.pi / np.sqrt(3) / (s_hat * 5)),
           "check_nll_control": {"paper": nll_s(S0, chk), "fitted": nll_s(s_hat, chk)},
           "check_nll_transition": {"paper": nll_t([TS0, A0], Pc, S0), "fitted": nll_t(th, Pc, s_hat)},
           "check_control_accuracy": {"paper": float(((diff(chk) * S0 > 0) == y(chk)).mean())}}
    from sklearn.metrics import roc_auc_score
    res["check_control_auc"] = float(roc_auc_score(y(chk), diff(chk)))
    (RESULTS / "positioning").mkdir(parents=True, exist_ok=True)
    (RESULTS / "positioning" / "obso_params.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
