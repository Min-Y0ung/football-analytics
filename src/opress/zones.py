"""Pitch zones, shot xG and zone values on the PFF World Cup 2022 data.

shots()        every PFF shot (shoot-outs dropped) with a location xG: logistic regression
               on distance, goal-mouth angle and log distance, fitted on those shots.
net_xg()       xG of the pressing team - xG of the opponent over the T s after each press.
zone_weights() W(zone) = mean net xG after successful presses - after failed presses,
               6 bands along the pitch in the pressing team's orientation, match
               bootstrap CI.  A press credit (xP points) x W(zone) is in goals.
LINE, positions()  PFF roster position -> DEF / MID / FWD line.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .pff import RAW, match_ids

BANDS = [-53, -35, -17.5, 0, 17.5, 35, 53]
ZONES = ["own box area", "own third", "own half", "opp half", "opp third", "opp box area"]


def shots() -> pd.DataFrame:
    rows = []
    for mid in match_ids():
        for x in json.loads((RAW / "Event Data" / f"{mid}.json").read_text()):
            pe = x.get("possessionEvents") or {}
            ge = x.get("gameEvents") or {}
            if pe.get("possessionEventType") != "SH" or ge.get("period") == 5:
                continue
            b = (x.get("ball") or [{}])[0]
            if b.get("x") is None:
                continue
            rows.append(dict(match_id=mid, t=x["startTime"], period=ge["period"], team_id=str(ge["teamId"]),
                             x=b["x"], y=b["y"], goal=pe.get("shotOutcomeType") == "G"))
    s = pd.DataFrame(rows)
    gx = 52.5 - s.x.abs()
    s["dist"] = np.hypot(gx, s.y)
    # angle subtended by the goal mouth (7.32 m)
    s["angle"] = np.abs(np.arctan2(7.32 * gx, gx**2 + s.y**2 - (7.32 / 2) ** 2))
    X = s[["dist", "angle"]].to_numpy()
    lr = LogisticRegression().fit(np.column_stack([X, np.log1p(s.dist)]), s.goal)
    s["xg"] = lr.predict_proba(np.column_stack([X, np.log1p(s.dist)]))[:, 1]
    return s


def net_xg(pr: pd.DataFrame, s: pd.DataFrame, T: float) -> np.ndarray:
    out = np.zeros(len(pr))
    for mid, g in pr.groupby("match_id"):
        sm = s[s.match_id == mid]
        st, sp, steam, sxg = sm.t.to_numpy(), sm.period.to_numpy(), sm.team_id.to_numpy(), sm.xg.to_numpy()
        for i, r in zip(g.index, g.itertuples()):
            w = (st > r.t) & (st <= r.t + T) & (sp == r.period)
            out[i] = sxg[w & (steam == r.team_id)].sum() - sxg[w & (steam != r.team_id)].sum()
    return out


def zone_weights(pr, col, rng, B=1000):
    res = {}
    matches = pr.match_id.unique()
    for z, g in pr.groupby("zone", observed=True):
        w = g[g.label == 1][col].mean() - g[g.label == 0][col].mean()
        boot = []
        by = {m: gg for m, gg in g.groupby("match_id")}
        for _ in range(B):
            bb = pd.concat([by[m] for m in rng.choice(matches, len(matches)) if m in by])
            boot.append(bb[bb.label == 1][col].mean() - bb[bb.label == 0][col].mean())
        res[z] = {"weight": float(w), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                  "n": len(g), "after_success": float(g[g.label == 1][col].mean()),
                  "after_fail": float(g[g.label == 0][col].mean())}
    return res


LINE = {"GK": "GK", "LCB": "DEF", "RCB": "DEF", "MCB": "DEF", "CB": "DEF", "LB": "DEF", "RB": "DEF",
        "LWB": "DEF", "RWB": "DEF", "D": "DEF", "DM": "MID", "CM": "MID", "LM": "MID", "RM": "MID",
        "AM": "MID", "M": "MID", "LW": "FWD", "RW": "FWD", "CF": "FWD", "F": "FWD"}


def positions(mid: str) -> dict:
    roster = json.loads((RAW / "Rosters" / f"{mid}.json").read_text())
    return {r["player"]["id"]: r["positionGroupType"] for r in roster}
