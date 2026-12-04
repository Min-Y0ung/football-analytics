"""Step 4. Put StatsBomb WC2022 pressure events (analyst-tagged) onto PFF tracking frames.

1. Pair StatsBomb and PFF matches by the two team names.
2. Clock: StatsBomb timestamps count from the start of each period; PFF frames carry the
   broadcast video time.  Map with PFF's own events, which have both the video time
   (startTime) and the game clock: per period, interpolate video time on game clock.
   Also try the plain "period start + t" mapping from the PFF metadata.
3. Check: at the mapped frame, how far is the StatsBomb press location from the nearest
   player of the pressing team, and from the ball?  Scan a global shift of -3..+3 s per
   match to see whether the clocks are offset.  The mapping used is "period start + t"
   (interpolation when the start is missing) plus the best shift of each match.
4. Presser: the PFF player of the pressing team whose full name (players.csv) is most
   similar to the StatsBomb presser's name (named_presser, name_sim); the nearest player
   is kept as a fallback.

StatsBomb WC2022 match list: data/sb/matches_wc2022.json (StatsBomb open data,
matches/43/106.json), downloaded on first run.

python scripts/04_sync_statsbomb_pff.py -> results/sb_pff_sync.json, data/sb_presses_on_pff.pkl
"""
from __future__ import annotations

import json
import sys
import unicodedata
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.dfl import attack_dir  # noqa: E402
from opress.paths import DATA, RESULTS  # noqa: E402
from opress.pff import RAW, load_match, match_ids  # noqa: E402
from opress.sb360 import BASE  # noqa: E402

ALIAS = {"south korea": "korea republic", "iran": "ir iran", "united states": "usa"}
SHIFTS = np.round(np.arange(-3, 3.01, 0.2), 1)


def norm(s: str) -> str:
    s = s.lower().replace("women's", "").strip()
    return ALIAS.get(s, s)


def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def pair_matches():
    path = DATA / "sb" / "matches_wc2022.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/matches/43/106.json", timeout=120) as r:
            path.write_bytes(r.read())
    sb = json.loads(path.read_text())
    out = {}
    for mid in match_ids():
        meta = json.loads((RAW / "Metadata" / f"{mid}.json").read_text())[0]
        h, a = meta["homeTeam"]["name"], meta["awayTeam"]["name"]
        best = max(sb, key=lambda x: max(sim(h, x["home_team"]["home_team_name"]) + sim(a, x["away_team"]["away_team_name"]),
                                         sim(h, x["away_team"]["away_team_name"]) + sim(a, x["home_team"]["home_team_name"])))
        sh, sa = best["home_team"]["home_team_name"], best["away_team"]["away_team_name"]
        straight = sim(h, sh) + sim(a, sa) >= sim(h, sa) + sim(a, sh)
        team_map = {sh: meta["homeTeam"]["id"], sa: meta["awayTeam"]["id"]} if straight else \
            {sh: meta["awayTeam"]["id"], sa: meta["homeTeam"]["id"]}
        score = max(sim(h, sh) + sim(a, sa), sim(h, sa) + sim(a, sh)) / 2
        out[mid] = dict(sb_id=best["match_id"], team_map=team_map, score=score, names=(h, a, sh, sa))
    return out


def clock_map(mid):
    """period -> (game seconds since period start, video time) anchor arrays."""
    ev = json.loads((RAW / "Event Data" / f"{mid}.json").read_text())
    meta = json.loads((RAW / "Metadata" / f"{mid}.json").read_text())[0]
    rows = [(x["gameEvents"]["period"], x["gameEvents"]["startGameClock"], x["startTime"]) for x in ev
            if x["gameEvents"].get("startGameClock") is not None and x["gameEvents"].get("period") in (1, 2)]
    d = pd.DataFrame(rows, columns=["period", "clock", "video"])
    out = {}
    for per, g in d.groupby("period"):
        base = g.clock.min()  # PFF period-2 clock starts at 45:00
        g = g.sort_values("video")
        out[per] = (g.clock.to_numpy() - base, g.video.to_numpy())
    out["start"] = {1: meta["startPeriod1"], 2: meta["startPeriod2"]}
    return out


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def named_presser(kp: pd.DataFrame, sb: pd.DataFrame) -> pd.DataFrame:
    """PFF player whose full name best matches the StatsBomb presser's name."""
    P = pd.read_csv(RAW / "players.csv")
    P["full"] = (P.firstName.fillna("") + " " + P.lastName.fillna("")).str.strip()
    full = dict(zip(P.id.astype(str), P.full))
    sb = sb.set_index("event_id")
    rows = []
    for mid, g in kp.groupby("match_id", sort=False):
        m = load_match(mid)
        pl, d = m["players"], attack_dir(m)
        for r in g.itertuples():
            idx = np.where(pl.team_id.astype(str) == r.team_id)[0]
            s, j = max((SequenceMatcher(None, _ascii(r.sb_presser),
                                        _ascii(full.get(str(pl.player_id.iat[i]), pl.name.iat[i]))).ratio(), i) for i in idx)
            p = m["xy"][r.frame, j] * d[(r.team_id, r.period)]
            e = sb.loc[r.sb_event]
            rows.append((j, s, np.hypot(p[0] - e.press_x, p[1] - e.press_y)))
    kp = kp.copy()
    kp["named_presser"], kp["name_sim"], kp["named_dist"] = map(list, zip(*rows)) if rows else ([], [], [])
    return kp


def main():
    pairs = pair_matches()
    sb_all = pd.read_pickle(DATA / "sb360_pressures.pkl")
    sb = sb_all
    sb = sb[sb.competition == "wc2022"]
    res, keep = {}, []
    for mid, pinfo in pairs.items():
        s = sb[sb.match_id == pinfo["sb_id"]]
        s = s[s.period.isin([1, 2])]
        if s.empty:
            continue
        m = load_match(mid)
        fr, xy, pl = m["frames"], m["xy"], m["players"]
        dirs = attack_dir(m)
        cm = clock_map(mid)
        t_fr = fr.t.to_numpy()
        team = pl.team_id.astype(str).to_numpy()
        out = {"n": len(s), "pair_score": round(pinfo["score"], 2), "names": pinfo["names"]}
        for method in ("interp", "start"):
            if method == "interp":
                vt = np.array([np.interp(r.t, *cm[int(r.period)]) for r in s.itertuples()])
            else:
                vt = np.array([cm["start"][int(r.period)] + r.t if cm["start"][int(r.period)] is not None
                               else np.interp(r.t, *cm[int(r.period)]) for r in s.itertuples()])
            med = []
            for sh in SHIFTS:
                dist = []
                for r, v in zip(s.itertuples(), vt + sh):
                    k = int(np.clip(np.searchsorted(t_fr, v), 0, len(t_fr) - 1))
                    tid = str(pinfo["team_map"].get(r.team))
                    d = dirs.get((tid, int(r.period)))
                    if d is None:
                        continue
                    p = xy[k][team == tid] * d
                    p = p[~np.isnan(p[:, 0])]
                    if len(p):
                        dist.append(np.hypot(*(p - [r.press_x, r.press_y]).T).min())
                med.append(np.median(dist) if dist else np.nan)
            med = np.array(med)
            b = int(np.nanargmin(med))
            out[method] = {"median_dist_at_0": round(float(med[SHIFTS == 0][0]), 2),
                           "best_shift": float(SHIFTS[b]), "median_dist_best": round(float(med[b]), 2)}
            if method == "start":
                out["_vt"] = vt
        res[mid] = out
        # keep the per-press mapping (interp, best shift) with distances
        vt = out.pop("_vt") + out["start"]["best_shift"]
        for r, v in zip(s.itertuples(), vt):
            k = int(np.clip(np.searchsorted(t_fr, v), 0, len(t_fr) - 1))
            tid = str(pinfo["team_map"].get(r.team))
            d = dirs.get((tid, int(r.period)))
            if d is None:
                continue
            cand = np.where((team == tid) & ~np.isnan(xy[k, :, 0]))[0]
            if not len(cand):
                continue
            dd = np.hypot(*(xy[k, cand] * d - [r.press_x, r.press_y]).T)
            keep.append(dict(match_id=mid, sb_event=r.event_id, frame=k, team_id=tid, period=int(r.period),
                             presser=int(cand[dd.argmin()]), presser_dist=float(dd.min()), sb_presser=r.presser,
                             pff_presser_name=pl.name.iat[int(cand[dd.argmin()])], label=bool(r.label)))
        print(mid, out, flush=True)
    kp = pd.DataFrame(keep)
    kp["name_ok"] = [SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.5 or b.lower().split()[-1] in a.lower()
                     for a, b in zip(kp.sb_presser, kp.pff_presser_name)]
    kp = named_presser(kp, sb_all)
    kp.to_pickle(DATA / "sb_presses_on_pff.pkl")
    summ = {"matches": len(res), "presses": len(kp),
            "presser_within_2m": float((kp.presser_dist < 2).mean()), "presser_within_5m": float((kp.presser_dist < 5).mean()),
            "nearest_is_sb_presser_by_name": float(kp.name_ok.mean()),
            "named_presser_found": float((kp.name_sim > 0.6).mean()),
            "best_shift_start": pd.Series([r["start"]["best_shift"] for r in res.values()]).describe().round(2).to_dict(),
            "median_dist_interp_at_0": float(np.median([r["interp"]["median_dist_at_0"] for r in res.values()])),
            "median_dist_start_at_0": float(np.median([r["start"]["median_dist_at_0"] for r in res.values()])),
            "median_dist_best": float(np.median([r["start"]["median_dist_best"] for r in res.values()])),
            "per_match": res}
    (RESULTS / "sb_pff_sync.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_match"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
