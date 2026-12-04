"""Extract StatsBomb 360 pressure events with exPress-style labels.

Each row is one Pressure event: presser location, the 360 freeze frame
(converted to metres, pressing team attacking +x) and the label
"the pressing team makes a possession action within 5 s" (exPress,
possession_change_by_5_seconds).
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_X, SB_Y = 120.0, 80.0
PITCH_X, PITCH_Y = 105.0, 68.0

# exPress: possession actions by the pressing team (SPADL pass/dribble/cross/shot
# + delayed set pieces).  In raw StatsBomb, SPADL "dribble" is a Carry.
POSSESSION_TYPES = {"Pass", "Carry", "Dribble", "Shot"}

COMPETITIONS = {
    "euro2020": (55, 43),
    "euro2024": (55, 282),
    "lev2324": (9, 281),
    "wc2022": (43, 106),
}


def _get(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def _to_m(loc):
    """StatsBomb 120x80 (origin top-left) -> metres, origin at centre, y up."""
    x = loc[0] / SB_X * PITCH_X - PITCH_X / 2
    y = (SB_Y - loc[1]) / SB_Y * PITCH_Y - PITCH_Y / 2
    return x, y


def _seconds(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def match_pressures(match_id: int) -> pd.DataFrame:
    events = _get(f"{BASE}/events/{match_id}.json")
    frames = {f["event_uuid"]: f for f in _get(f"{BASE}/three-sixty/{match_id}.json")}
    ev = pd.DataFrame(
        {
            "id": [e["id"] for e in events],
            "type": [e["type"]["name"] for e in events],
            "team": [e["team"]["name"] for e in events],
            "period": [e["period"] for e in events],
            "t": [_seconds(e["timestamp"]) for e in events],
        }
    )
    rows = []
    for i, e in enumerate(events):
        if e["type"]["name"] != "Pressure" or e["period"] > 4 or "location" not in e:
            continue
        ff = frames.get(e["id"])
        if ff is None or not ff["freeze_frame"]:
            continue
        t0, per, team = ev.t[i], ev.period[i], ev.team[i]
        win = ev[(ev.period == per) & (ev.t >= t0) & (ev.t <= t0 + 5.0)]
        label = bool(((win.team == team) & win.type.isin(POSSESSION_TYPES)).any())
        px, py = _to_m(e["location"])
        players = []
        for p in ff["freeze_frame"]:
            if p["actor"]:
                continue
            x, y = _to_m(p["location"])
            # teammate is relative to the actor (= presser), so teammate = pressing side
            players.append((x, y, bool(p["teammate"]), bool(p["keeper"])))
        rows.append(
            dict(
                match_id=match_id,
                event_id=e["id"],
                period=per,
                t=t0,
                team=team,
                presser=e.get("player", {}).get("name"),
                press_x=px,
                press_y=py,
                players=players,
                label=label,
            )
        )
    return pd.DataFrame(rows)


def build(out: Path, workers: int = 8) -> pd.DataFrame:
    jobs = []
    for name, (cid, sid) in COMPETITIONS.items():
        for m in _get(f"{BASE}/matches/{cid}/{sid}.json"):
            jobs.append((name, m["match_id"]))

    def run(job):
        name, mid = job
        df = match_pressures(mid)
        df["competition"] = name
        return df

    with ThreadPoolExecutor(workers) as ex:
        dfs = list(ex.map(run, jobs))
    df = pd.concat(dfs, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    return df
