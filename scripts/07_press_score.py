"""Step 7. Press-quality score: off-ball credit inside our tracking presses (step 3).

credit_j = xP(actual) - xP(j at ghost), xP = the XP_KIND ensemble of step 6 (base_t:
exPress features + 6-second context); the context is a press-level feature, identical
for the actual and the ghost rows.  Ghosts: linear (the score) and man (comparison).
value_j = credit_j x W(zone), zone weights estimated on these presses (net xG over the
15 s after success - after failure, zones.zone_weights).

python scripts/07_press_score.py [--workers 6] -> results/press/<match>.pkl, results/press/credits.pkl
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
from opress.context import ctx_features  # noqa: E402
from opress.credit import minutes_played, press_rows  # noqa: E402
from opress.dfl import attack_dir  # noqa: E402
from opress.ghosts import make_ghost  # noqa: E402
from opress.paths import RESULTS, SEEDS, XP_KIND  # noqa: E402
from opress.pff import load_match, match_ids  # noqa: E402
from opress.zones import BANDS, LINE, ZONES, net_xg, positions, shots, zone_weights  # noqa: E402

OUT = RESULTS / "press"
KIND = XP_KIND
GHOSTS = ("linear", "man")


def rule_presses(mid, m):
    """Our tracking presses (step 3) + event-based since_loss: seconds since the pressing
    team's last on-ball (OTB) event in the period, capped at 60 (as in step 2)."""
    p = pickle.loads((RESULTS / "presses" / f"{mid}.pkl").read_bytes())["presses"].reset_index(drop=True)
    p = p[["frame", "period", "t", "team_id", "presser", "carrier", "label"]].copy()
    ev = m["events"]
    since = []
    for r in p.itertuples():
        e = ev[(ev.team_id == str(r.team_id)) & (ev.period == r.period) & (ev.t < r.t)]
        since.append(60.0 if e.empty else min(60.0, r.t - e.t.max()))
    p["since_loss"] = since
    p["match_id"] = mid
    p["press"] = np.arange(len(p))
    p["press_uid"] = mid + ":" + p.press.astype(str)
    return p


def run(mid):
    path = OUT / "matches" / f"{mid}.pkl"
    if path.exists():
        return mid, "cached"
    models = [pickle.loads((RESULTS / "xp" / "models.pkl").read_bytes())[(KIND, s)] for s in SEEDS]
    m = load_match(mid)
    p = rule_presses(mid, m)
    pl = m["players"]
    mins = minutes_played(m)
    pos = positions(mid)
    out = []
    ctx = ctx_features(p.since_loss.to_numpy())
    for g in GHOSTS:
        gh = make_ghost(g, m)
        Xa, Xc, idx = press_rows(m, p, KIND.removesuffix("_t"), gh)
        Xa = np.hstack([Xa, ctx])
        Xc = np.hstack([Xc, ctx[idx.press.to_numpy()]])
        pa = np.mean([md.predict_proba(Xa)[:, 1] for md in models], 0)
        pc = np.mean([md.predict_proba(Xc)[:, 1] for md in models], 0)
        c = idx[["press", "player"]].copy()
        c["xp_actual"], c["xp_cf"] = pa[c.press], pc
        c["credit"] = c.xp_actual - c.xp_cf
        c["ghost"] = g
        if hasattr(gh, "mode"):
            fr = p.frame.to_numpy()[c.press]
            c["mode"] = [gh.mode.get((int(f), int(j)), "zonal") for f, j in zip(fr, c.player)]
        out.append(c)
    c = pd.concat(out, ignore_index=True)
    c["match_id"] = mid
    c["press_uid"] = p.press_uid.to_numpy()[c.press]
    c["player_id"] = pl.player_id.iloc[c.player].astype(str).values
    c["name"] = pl.name.iloc[c.player].values
    c["team"] = pl.team.iloc[c.player].values
    c["minutes"] = mins[c.player]
    c["pos"] = pl.player_id.iloc[c.player].map(pos).values
    c["line"] = pd.Series(c.pos).map(LINE).fillna("MID").values
    # carrier x in the pressing team's orientation, for the zone
    d = attack_dir(m)
    sign = np.array([d[(t, per)] for t, per in zip(p.team_id, p.period)])
    p["x"] = m["xy"][p.frame.to_numpy(), p.carrier.to_numpy(), 0] * sign
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"credits": c, "presses": p,
                                   "minutes": pd.DataFrame({"player_id": pl.player_id.astype(str), "name": pl.name,
                                                            "team": pl.team, "minutes": mins})}))
    return mid, f"{len(p)} presses, {len(c)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", help="score these matches only, skip the pooled step")
    a = ap.parse_args()
    if a.only:
        for mid in a.only:
            print(*run(mid))
        return
    mids = match_ids()
    with Pool(a.workers) as pool:
        for mid, msg in pool.imap_unordered(run, mids):
            print(mid, msg, flush=True)
    D = [pickle.loads((OUT / "matches" / f"{m}.pkl").read_bytes()) for m in mids]
    pr = pd.concat([d["presses"] for d in D], ignore_index=True)
    c = pd.concat([d["credits"] for d in D], ignore_index=True)
    pr["team_id"] = pr.team_id.astype(str)
    pr["label"] = pr.label.astype(int)
    pr["zone"] = pd.cut(pr.x, BANDS, labels=ZONES)
    s = shots()
    pr["net15"] = net_xg(pr, s, 15)
    W = zone_weights(pr, "net15", np.random.default_rng(0))
    print({z: round(v["weight"], 4) for z, v in W.items()})
    w = pr.set_index("press_uid").zone.astype(str).map({z: v["weight"] for z, v in W.items()})
    c["zone"] = c.press_uid.map(pr.set_index("press_uid").zone.astype(str))
    c["xp_val"] = c.credit * c.press_uid.map(w).astype(float).fillna(0)
    c.to_pickle(OUT / "credits.pkl")
    pr.to_pickle(OUT / "presses.pkl")
    pd.concat([d["minutes"].assign(match_id=m) for d, m in zip(D, mids)]).to_pickle(OUT / "minutes.pkl")
    (OUT / "zone_value.json").write_text(json.dumps(W, indent=1, default=str))


if __name__ == "__main__":
    main()
