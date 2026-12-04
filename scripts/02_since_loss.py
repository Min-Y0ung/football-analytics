"""Step 2. 6-second-rule context for every StatsBomb pressure event (360 train + test).

since_loss = seconds between the pressure and the pressing team's last on-ball action
(Pass, Carry, Dribble, Shot, Ball Receipt*) in the same period, capped at CAP.  The
same event-based definition is used for the World Cup presses placed on PFF tracking,
so training and application share one definition.

python scripts/02_since_loss.py -> data/sb/events/<id>.json (cache), data/sb360_since.pkl
"""
from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import DATA  # noqa: E402
from opress.sb360 import BASE, COMPETITIONS, _seconds  # noqa: E402

EV = DATA / "sb" / "events"
ON_BALL = {"Pass", "Carry", "Dribble", "Shot", "Ball Receipt*"}
CAP = 60.0


def get_events(mid: int) -> list:
    path = EV / f"{mid}.json"
    if not path.exists():
        with urllib.request.urlopen(f"{BASE}/events/{mid}.json", timeout=120) as r:
            path.write_bytes(r.read())
    return json.loads(path.read_text())


def since_for_match(mid: int) -> list:
    ev = get_events(mid)
    last = {}  # (team, period) -> t of last on-ball action
    out = []
    for e in ev:  # events are in time order within a period
        per, t, team, typ = e["period"], _seconds(e["timestamp"]), e["team"]["name"], e["type"]["name"]
        if typ == "Pressure":
            prev = last.get((team, per))
            out.append((e["id"], CAP if prev is None else min(CAP, max(0.0, t - prev))))
        if typ in ON_BALL:
            last[(team, per)] = t
    return out


def main():
    EV.mkdir(parents=True, exist_ok=True)
    ids = []
    for name, (cid, sid) in COMPETITIONS.items():
        with urllib.request.urlopen(f"{BASE}/matches/{cid}/{sid}.json", timeout=120) as r:
            ids += [m["match_id"] for m in json.load(r)]
    with ThreadPoolExecutor(8) as ex:
        rows = [x for part in ex.map(since_for_match, ids) for x in part]
    s = pd.DataFrame(rows, columns=["event_id", "since_loss"])
    s.to_pickle(DATA / "sb360_since.pkl")
    sb = pd.read_pickle(DATA / "sb360_pressures.pkl").merge(s, on="event_id", how="left")
    print("matches", len(ids), "pressures with context", sb.since_loss.notna().mean().round(4))
    b = pd.cut(sb.since_loss, [-0.01, 3, 6, 10, 20, 61])
    print(sb.groupby(b, observed=True).label.agg(["size", "mean"]).round(3))


if __name__ == "__main__":
    main()
