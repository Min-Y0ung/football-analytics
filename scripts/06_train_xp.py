"""Step 6. Train xP on 360 (Euro 2020/2024 + Leverkusen) with and without the 6-second context.

Kinds: base, lanes_soft, base_t, lanes_soft_t  (_t = + since_loss features).
Tests: 360 World Cup 2022 (exPress test set) and the StatsBomb presses on PFF tracking
(step 5), each with DeLong tests for the context gain.  3 seeds per kind, averaged.

python scripts/06_train_xp.py -> results/xp/models.pkl, results/xp/eval.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.context import ctx_features  # noqa: E402
from opress.dfl import attack_dir  # noqa: E402
from opress.features import featurize  # noqa: E402
from opress.model import TEST, TRAIN, make_model, sb_matrix  # noqa: E402
from opress.pff import load_match  # noqa: E402
from opress.paths import DATA, RESULTS, SEEDS  # noqa: E402
from opress.press import oriented_frame  # noqa: E402
from opress.stats import delong  # noqa: E402

KINDS = ("base", "lanes_soft", "base_t", "lanes_soft_t")
OUT = RESULTS / "xp"


def with_ctx(X, since, kind):
    return np.hstack([X, ctx_features(since)]) if kind.endswith("_t") else X


def pff_matrix(p: pd.DataFrame, kind: str) -> np.ndarray:
    base = kind.removesuffix("_t")
    rows = []
    for mid, g in p.groupby("match_id", sort=False):
        m = load_match(mid)
        dirs = attack_dir(m)
        for r in g.itertuples():
            xy, mates, opps = oriented_frame(m, r.frame, r.team_id, dirs[(r.team_id, r.period)])
            mates[r.presser] = False
            rows.append(featurize(xy[r.presser], xy[mates], xy[opps], base))
    return with_ctx(np.vstack(rows), p.since_loss.to_numpy(), kind)


def main():
    sb = pd.read_pickle(DATA / "sb360_pressures.pkl").merge(
        pd.read_pickle(DATA / "sb360_since.pkl"), on="event_id", how="left")
    tr, te = sb.competition.isin(TRAIN).to_numpy(), sb.competition.isin(TEST).to_numpy()
    y = sb.label.to_numpy().astype(int)
    p = pd.read_pickle(OUT / "presses_sb.pkl")
    p = p.sort_values(["match_id", "press"]).reset_index(drop=True)
    yp = p.label.to_numpy().astype(int)
    models, pred360, predpff = {}, {}, {}
    base_X = {}
    for kind in KINDS:
        b = kind.removesuffix("_t")
        if b not in base_X:
            base_X[b] = sb_matrix(sb, b)
        X = with_ctx(base_X[b], sb.since_loss.to_numpy(), kind)
        Xp = pff_matrix(p, kind)
        a, c = [], []
        for s in SEEDS:
            mdl = make_model(s).fit(X[tr], y[tr])
            models[(kind, s)] = mdl
            a.append(mdl.predict_proba(X[te])[:, 1])
            c.append(mdl.predict_proba(Xp)[:, 1])
        pred360[kind], predpff[kind] = np.mean(a, 0), np.mean(c, 0)
        print(kind, "360 WC AUC %.4f" % roc_auc_score(y[te], pred360[kind]),
              "PFF-SB AUC %.4f" % roc_auc_score(yp, predpff[kind]), flush=True)
    res = {"n_360_test": int(te.sum()), "n_pff": len(p), "auc": {}, "delong": {}}
    for k in KINDS:
        res["auc"][k] = {"360_wc": roc_auc_score(y[te], pred360[k]), "pff_sb": roc_auc_score(yp, predpff[k])}
    for a, b in (("base", "base_t"), ("lanes_soft", "lanes_soft_t"), ("base", "lanes_soft"), ("base", "lanes_soft_t")):
        res["delong"][f"{a}->{b}"] = {"360_wc": delong(y[te], pred360[a], pred360[b]),
                                      "pff_sb": delong(yp, predpff[a], predpff[b])}
    p = p.assign(**{f"xp_{k}": predpff[k] for k in KINDS})
    p.to_pickle(OUT / "presses_sb.pkl")
    (OUT / "models.pkl").write_bytes(pickle.dumps(models))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["delong"], indent=1))


if __name__ == "__main__":
    main()
