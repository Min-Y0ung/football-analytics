"""Step 13. Role checks: how the two scores behave by position.

Answers four questions raised when presenting the scores:
1. Who presses?  Presses per 90 by position group, and where on the pitch.  Centre-backs
   rarely step up, so the press score credits the off-ball teammates of the presser
   (a centre-back still gets rows as cover) and leaves the own third to the positioning score.
2. Where does Shapley change the positioning credit?  Mean one-at-a-time vs Shapley credit
   by position group and, for centre-backs, by ball zone.  Overlap (two defenders covering
   the same cells, so removing one alone changes nothing) is concentrated in the own box.
3. How many players does the split-half reliability use?  Players with >= 4 matches of
   >= 45 min (step 10), and how many matches the even split keeps on average.  Also a
   Spearman-Brown projection to a 34-match league season (assumes the same per-match noise).
4. Are the two ratings related within each line?

python scripts/13_role_checks.py -> results/role_checks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import RESULTS  # noqa: E402
from opress.scores import PRESS_ZONES, positioning_rows, press_rows  # noqa: E402

ZONE_ORDER = ["own box area", "own third", "own half", "opp half", "opp third", "opp box area"]
SEASON_MATCHES = 34


def group(pos) -> str:
    p = str(pos)
    if p.endswith("CB"):
        return "CB"
    if p in ("RB", "LB", "RWB", "LWB"):
        return "FB"
    if p in ("CM", "DM", "AM", "RM", "LM"):
        return "MID"
    if p in ("CF", "LW", "RW"):
        return "FWD"
    return "other"


def player_positions() -> pd.DataFrame:
    c = pd.read_pickle(RESULTS / "press" / "credits.pkl")
    c["match_id"] = c.match_id.astype(str)
    c["player_id"] = c.player_id.astype(str)
    return c.drop_duplicates(["match_id", "player"])[["match_id", "player", "player_id", "pos", "minutes"]]


def who_presses(pp: pd.DataFrame) -> dict:
    pr = pd.read_pickle(RESULTS / "press" / "presses.pkl")
    pr["match_id"] = pr.match_id.astype(str)
    pr = pr.merge(pp.rename(columns={"player": "presser"}), on=["match_id", "presser"], how="left")
    pr["g"] = pr.pos.map(group)
    mins = pp.assign(g=pp.pos.map(group)).groupby("g").minutes.sum()
    out = {}
    for g, d in pr.groupby("g"):
        if g == "other":
            continue
        n_zone = d.zone.value_counts().reindex(ZONE_ORDER, fill_value=0)
        out[g] = {
            "presses": int(len(d)),
            "per90_outside_own_third": float(d.zone.isin(PRESS_ZONES).sum() / mins[g] * 90),
            "share_in_own_third_or_box": float(n_zone[["own box area", "own third"]].sum() / len(d)),
            "regain_rate": float(d.label.mean()),
        }
    x = press_rows()
    x["g"] = x.pos.map(group)
    for g in ("CB", "FB"):
        d = x[x.g == g]
        out[g]["credit_rows_as_teammate"] = int(len(d))
        out[g]["zero_credit_share"] = float((d.credit == 0).mean())
    return out


def shapley_by_role(pp: pd.DataFrame) -> dict:
    o = positioning_rows()
    o["match_id"] = o.match_id.astype(str)
    o["player_id"] = o.player_id.astype(str)
    pos = pp.drop_duplicates(["match_id", "player_id"]).set_index(["match_id", "player_id"]).pos
    o["g"] = pos.reindex(pd.MultiIndex.from_frame(o[["match_id", "player_id"]])).map(group).to_numpy()
    scale = 1e4  # 1/10,000 goals per one-second frame
    by_g = {g: {"frames": int(len(d)), "single": float(d.obso_single.mean() * scale),
                "shapley": float(d.obso_shap.mean() * scale),
                "ratio": float(d.obso_shap.sum() / d.obso_single.sum())}
            for g, d in o.groupby("g") if g != "other"}
    cb = o[o.g == "CB"]
    by_zone = {z: {"single": float(d.obso_single.mean() * scale), "shapley": float(d.obso_shap.mean() * scale),
                   "ratio": float(d.obso_shap.sum() / d.obso_single.sum())}
               for z, d in cb.groupby("zone")}
    return {"unit": "1/10,000 goals per frame", "by_group": by_g,
            "centre_backs_by_zone": {z: by_zone[z] for z in ZONE_ORDER if z in by_zone}}


def reliability_sample() -> dict:
    ev = json.loads((RESULTS / "eval.json").read_text())
    o = positioning_rows()
    pm = o.groupby(["match_id", "player_id"]).minutes.first().reset_index()
    nm = pm[pm.minutes >= 45].groupby("player_id").size()
    m = nm[nm >= 4]
    used = float((m // 2 * 2).mean())  # an odd match is left out of each split
    k = SEASON_MATCHES / used
    proj = {name: float(k * ev[name]["reliability_SB"] / (1 + (k - 1) * ev[name]["reliability_SB"]))
            for name in ("press", "pos_shap")}
    return {"players": int(len(m)), "mean_matches": float(m.mean()), "mean_matches_used": used,
            "season_projection_34": proj,
            "note": "Spearman-Brown projection; assumes the same per-match noise and stable ability"}


def ratings_by_line() -> dict:
    b = pd.read_csv(RESULTS / "ratings" / "both.csv")
    return {line: {"players": int(len(d)), "rho_press_positioning": float(stats.spearmanr(d.press, d.positioning).statistic)}
            for line, d in b.groupby("line")}


def main():
    pp = player_positions()
    res = {"who_presses": who_presses(pp), "shapley_by_role": shapley_by_role(pp),
           "reliability_sample": reliability_sample(), "ratings_by_line": ratings_by_line()}
    (RESULTS / "role_checks.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
