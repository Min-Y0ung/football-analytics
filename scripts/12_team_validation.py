"""Step 12. External check for the two scores: does a team's score predict the xG it concedes
in a DIFFERENT match?

Unit = team-match (64 matches x 2 teams).  Outcome = opponent xG in periods 1-2
(PFF shots, location xG from zone_value.shots; shoot-outs excluded).

Team-match scores
  pos     : mean over defending seconds of the sum of the players' Shapley OBSO credits = how much the real shape lowers danger vs the ordinary
            (ghost) shape.  pos_adj = same after removing the league mean per ball-x band,
            so teams that defend deep are not rewarded or punished for where the ball is.
  press   : mean over the team's presses of the summed off-ball credit (linear ghost),
            xp_val (credit x zone weight, goals), presses before our defensive third.
  danger  : mean OBSO danger the team allowed (the map the positioning score is built on).

Leave-one-match-out: predictor for (team, match m) = mean of the team's score over its
other matches.  Compared with
  base    : the team's own xG conceded in its other matches (the naive predictor)
  opp_att : the opponent's xG created in ITS other matches (opponent strength)
Spearman rho, partial rho given opp_att, and the gain over `base`; CIs by resampling teams.

python scripts/12_team_validation.py -> results/team_validation.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import RESULTS  # noqa: E402
from opress.pff import RAW, match_ids  # noqa: E402
from opress.scores import PRESS_ZONES, positioning_files  # noqa: E402
from opress.zones import BANDS, shots  # noqa: E402

B = 2000


def teams():
    rows = []
    for mid in match_ids():
        meta = json.loads((RAW / "Metadata" / f"{mid}.json").read_text())[0]
        h, a = meta["homeTeam"], meta["awayTeam"]
        rows += [dict(match_id=mid, team_id=str(h["id"]), team=h["name"], opp_id=str(a["id"])),
                 dict(match_id=mid, team_id=str(a["id"]), team=a["name"], opp_id=str(h["id"]))]
    return pd.DataFrame(rows)


def pos_scores():
    out = []
    for f in positioning_files():
        d = pickle.loads(f.read_bytes())
        c, fr = d["credits"], d["frames"]
        s = c.groupby("frame").obso_shap.sum().rename("shap")
        fr = fr.join(s, on="frame").dropna(subset=["shap"])
        out.append(fr[["match_id", "def_team", "ball_x", "shap", "danger"]])
    fr = pd.concat(out, ignore_index=True)
    fr["band"] = pd.cut(fr.ball_x, BANDS)
    fr["shap_adj"] = fr.shap - fr.groupby("band", observed=True).shap.transform("mean")
    g = fr.groupby(["match_id", "def_team"]).agg(pos=("shap", "mean"), pos_adj=("shap_adj", "mean"),
                                                  danger=("danger", "mean"))
    g.index = g.index.set_names(["match_id", "team_id"])
    return g.reset_index().astype({"match_id": str, "team_id": str})


def press_scores(tm):
    x = pd.read_pickle(RESULTS / "press" / "credits.pkl")
    x = x[(x.ghost == "linear") & x.zone.isin(PRESS_ZONES)]
    p = x.groupby(["match_id", "team", "press_uid"]).xp_val.sum().groupby(["match_id", "team"]).mean()
    p = p.rename("press").reset_index().astype({"match_id": str})
    return p.merge(tm[["match_id", "team", "team_id"]], on=["match_id", "team"]).drop(columns="team")


def loo(df, col, key="team_id"):
    """mean of col over the key's other matches."""
    s = df.groupby(key)[col].transform("sum")
    n = df.groupby(key)[col].transform("count")
    return (s - df[col]) / (n - 1)


def partial(y, x, z):
    ry, rx = rankdata(y), rankdata(x)
    rz = np.column_stack([np.ones(len(y))] + [rankdata(v) for v in z])
    e = lambda v: v - rz @ np.linalg.lstsq(rz, v, rcond=None)[0]
    return float(np.corrcoef(e(ry), e(rx))[0, 1])


def stats(d, pred, rng):
    d = d.dropna(subset=[pred, "y", "opp_att", "base"])
    tms = d.team_id.unique()
    by = {t: g for t, g in d.groupby("team_id")}

    def f(dd):
        return (spearmanr(dd[pred], dd.y)[0],
                partial(dd.y.values, dd[pred].values, [dd.opp_att.values]),
                partial(dd.y.values, dd[pred].values, [dd.opp_att.values, dd.base.values]))

    est = f(d)
    boot = np.array([f(pd.concat([by[t] for t in rng.choice(tms, len(tms))])) for _ in range(B)])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    names = ["rho", "partial_opp", "partial_opp_base"]
    return {"n": len(d), **{k: {"est": round(float(e), 3), "ci95": [round(float(ci[0, i]), 3), round(float(ci[1, i]), 3)],
                                "share_lt0": round(float((boot[:, i] < 0).mean()), 3)}
                            for i, (k, e) in enumerate(zip(names, est))}}


def main():
    rng = np.random.default_rng(0)
    tm = teams()
    s = shots()
    s = s[s.period.isin([1, 2])]
    xg = s.groupby(["match_id", "team_id"]).xg.sum()
    tm["xg_for"] = [xg.get((m, t), 0.0) for m, t in zip(tm.match_id, tm.team_id)]
    tm["y"] = [xg.get((m, o), 0.0) for m, o in zip(tm.match_id, tm.opp_id)]  # xG conceded
    tm = tm.merge(pos_scores(), on=["match_id", "team_id"], how="left").merge(press_scores(tm), on=["match_id", "team_id"], how="left")

    tm["base"] = loo(tm, "y")
    att = loo(tm, "xg_for")
    tm["opp_att"] = [dict(zip(zip(tm.match_id, tm.team_id), att)).get((m, o)) for m, o in zip(tm.match_id, tm.opp_id)]
    res = {"team_matches": len(tm), "teams": tm.team_id.nunique(),
           "matches_per_team": tm.groupby("team_id").size().describe().round(2).to_dict()}
    # same-match (not a fair test: OBSO uses shot location values) for reference
    res["same_match"] = {c: round(float(spearmanr(tm[c], tm.y, nan_policy="omit")[0]), 3)
                         for c in ["pos", "pos_adj", "danger", "press"]}
    for c in ["pos", "pos_adj", "press", "danger"]:
        tm[c + "_loo"] = loo(tm, c)
        res[c + "_other_matches"] = stats(tm, c + "_loo", rng)
    res["base_other_matches"] = {"rho": round(float(spearmanr(tm.base, tm.y)[0]), 3)}
    tm.to_pickle(RESULTS / "team_validation.pkl")
    (RESULTS / "team_validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
