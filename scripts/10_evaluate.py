"""Step 10. Internal checks of both scores.

Reliability: cross-match split-half.  Players with >= 4 matches of >= 45 min; their
matches are split at random into two halves, the per-row mean score is computed in each
half, and the Spearman correlation between halves is stepped up with Spearman-Brown.
R random splits; Shapley and one-at-a-time positioning use the same splits, so their
difference is paired.
Danger: does the OBSO danger of a defending second predict an opponent shot within
10 s?  AUC overall and within each pitch zone.
PFF analyst grades are not used: they grade the whole match (passing, shooting, ...),
not pressing or positioning.

python scripts/10_evaluate.py -> results/eval.json, results/{press,pos_single,pos_shap}_scores.pkl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import RESULTS  # noqa: E402
from opress.scores import positioning_frames, positioning_rows, press_rows  # noqa: E402
from opress.zones import BANDS, ZONES, shots  # noqa: E402

R = 200


def pm_table(c, col):
    pm = c.groupby(["match_id", "player_id"]).agg(s=(col, "sum"), n=(col, "size"), minutes=("minutes", "first"),
                                                 line=("line", "first")).reset_index()
    return pm[pm.minutes >= 45]


def splits(c, rng):
    pm = pm_table(c, "minutes")
    nm = pm.groupby("player_id").size()
    multi = pm[pm.player_id.isin(nm[nm >= 4].index)][["match_id", "player_id"]]
    out = []
    for _ in range(R):
        a = []
        for pid, s in multi.groupby("player_id"):
            i = rng.permutation(len(s))
            k = len(s) // 2
            a += [(pid, mm, 0) for mm in s.match_id.iloc[i[:k]]] + [(pid, mm, 1) for mm in s.match_id.iloc[i[k:2 * k]]]
        out.append(pd.DataFrame(a, columns=["player_id", "match_id", "half"]))
    return out


def reliability(c, col, sp):
    pm = pm_table(c, col)
    rs = []
    for s in sp:
        h = s.merge(pm, on=["player_id", "match_id"]).groupby(["player_id", "half"])[["s", "n"]].sum()
        h = (h.s / h.n).unstack().dropna()
        rs.append(stats.spearmanr(h[0], h[1]).statistic)
    rs = np.array(rs)
    return 2 * rs / (1 + rs)


def tournament(c, col):
    pm = pm_table(c, col)
    t = pm.groupby("player_id").agg(s=("s", "sum"), n=("n", "sum"), mn=("minutes", "sum"), line=("line", "first"))
    t = t[t.mn >= 180]
    t["score"] = t.s / t.n
    return t


def main():
    rng = np.random.default_rng(0)
    x = press_rows()
    o = positioning_rows()
    o["player_id"] = o.player_id.astype(str)
    sp = splits(o, rng)
    res, rel = {}, {}
    for name, c, col in (("press", x, "press_score"), ("pos_single", o, "obso_single_lz"), ("pos_shap", o, "obso_shap_lz")):
        r = reliability(c, col, sp)
        rel[name] = r
        t = tournament(c, col)
        res[name] = {"reliability_SB": float(r.mean()), "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                     "players_tournament": len(t), "rows": len(c)}
        print(name, res[name], flush=True)
        (t[["score", "line", "mn"]].assign(name=c.drop_duplicates("player_id").set_index("player_id").name)
         .to_pickle(RESULTS / f"{name}_scores.pkl"))
    dlt = rel["pos_shap"] - rel["pos_single"]
    res["shap_vs_single"] = {"mean_diff": float(dlt.mean()), "share_better": float((dlt > 0).mean()),
                             "ci95": [float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))]}
    tp, to = pd.read_pickle(RESULTS / "press_scores.pkl"), pd.read_pickle(RESULTS / "pos_shap_scores.pkl")
    j = tp.join(to, rsuffix="_o", how="inner")
    res["press_vs_positioning_rho"] = float(stats.spearmanr(j.score, j.score_o).statistic)
    # danger -> opponent shot within 10 s
    F = positioning_frames()
    s = shots()
    shot = np.zeros(len(F), bool)
    for mid, gg in F.groupby("match_id"):
        sm = s[s.match_id == mid]
        for i, r in zip(gg.index, gg.itertuples()):
            shot[i] = ((sm.t > r.t) & (sm.t <= r.t + 10) & (sm.period == r.period) & (sm.team_id != r.def_team)).any()
    F["shot10"] = shot
    F["zone"] = pd.cut(F.ball_x, BANDS, labels=ZONES).astype(str)
    res["danger"] = {"frames": len(F), "shot_rate": float(shot.mean()), "auc": roc_auc_score(shot, F.danger),
                     "within_zone_auc": {z: roc_auc_score(gg.shot10, gg.danger) for z, gg in F.groupby("zone")
                                         if gg.shot10.nunique() == 2}}
    (RESULTS / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k in ("shap_vs_single", "press_vs_positioning_rho", "danger")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
