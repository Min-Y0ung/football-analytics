"""Load PFF FC open FIFA World Cup 2022 data (64 matches) into the DFL match format.

Same dict as dfl.load_match:
  frames : DataFrame [t, period, ball_x, ball_y, owner, alive]   (~5 Hz: every 6th of 29.97 fps)
  xy     : float array [T, P, 2] metres, centre origin (NaN = not on pitch)
  players: DataFrame [player_id, name, team_id, team, jersey, gk]
  events : DataFrame [t, period, team_id, type, player_id]
t is the PFF video clock (seconds), shared by tracking and events.

Possession: the team of the latest on-the-ball (OTB) game event owns the ball; an
OUT event makes the ball dead until the next OTB event.  For press labels every OTB
event is a possession action ("OtherBallAction"), so "the pressing team makes a
possession action within 5 s" = it has the ball within 5 s.

Positions are broadcast tracking: players outside the camera view are ESTIMATED by
PFF.  They are used as given.
"""
from __future__ import annotations

import bz2
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "pff" / "FIFA World Cup 2022"
CACHE = ROOT / "data" / "pff_cache"
STEP = 6  # 29.97 fps -> ~5 Hz


def match_ids() -> list[str]:
    return sorted(p.stem for p in (RAW / "Metadata").glob("*.json"))


def _load_raw(mid: str) -> dict:
    meta = json.loads((RAW / "Metadata" / f"{mid}.json").read_text())[0]
    roster = json.loads((RAW / "Rosters" / f"{mid}.json").read_text())
    home_id, away_id = meta["homeTeam"]["id"], meta["awayTeam"]["id"]
    players = pd.DataFrame([
        dict(player_id=r["player"]["id"], name=r["player"]["nickname"], team_id=r["team"]["id"],
             team=r["team"]["name"], jersey=int(r["shirtNumber"]), gk=r["positionGroupType"] == "GK")
        for r in roster])
    players = players.sort_values(["team_id", "jersey"]).reset_index(drop=True)
    slot = {(t, j): i for i, (t, j) in enumerate(zip(players.team_id, players.jersey))}

    rows, pos = [], []
    with bz2.open(RAW / "Tracking Data" / f"{mid}.jsonl.bz2", "rt") as f:
        for n, line in enumerate(f):
            if n % STEP:
                continue
            d = json.loads(line)
            if d.get("period") is None or d.get("videoTimeMs") is None:
                continue
            b = (d.get("balls") or [None])[0]
            rows.append((d["videoTimeMs"] / 1000.0, int(d["period"]),
                         np.nan if not b or b.get("x") is None else b["x"],
                         np.nan if not b or b.get("y") is None else b["y"]))
            fr = {}
            for side, tid in (("homePlayers", home_id), ("awayPlayers", away_id)):
                for p in d.get(side) or []:
                    k = slot.get((tid, int(p["jerseyNum"])))
                    if k is not None and p.get("x") is not None:
                        fr[k] = (p["x"], p["y"])
            pos.append(fr)
    frames = pd.DataFrame(rows, columns=["t", "period", "ball_x", "ball_y"])
    xy = np.full((len(frames), len(players), 2), np.nan, dtype=np.float32)
    for k, fr in enumerate(pos):
        for j, v in fr.items():
            xy[k, j] = v

    ev_raw = json.loads((RAW / "Event Data" / f"{mid}.json").read_text())
    ev = pd.DataFrame([dict(t=e["startTime"], period=e["gameEvents"]["period"], team_id=str(e["gameEvents"]["teamId"]),
                            gtype=e["gameEvents"]["gameEventType"], player_id=str(e["gameEvents"]["playerId"]))
                       for e in ev_raw]).sort_values("t").reset_index(drop=True)
    # possession state per frame from OTB / OUT events
    otb = ev[(ev.gtype == "OTB") & (ev.team_id != "None")]
    out = ev[ev.gtype == "OUT"]
    marks = pd.concat([otb.assign(state=otb.team_id), out.assign(state="__dead__")]).sort_values("t")
    k = np.searchsorted(marks.t.to_numpy(), frames.t.to_numpy(), side="right") - 1
    state = np.where(k >= 0, marks.state.to_numpy()[k.clip(0)], "__dead__")
    same_period = np.where(k >= 0, marks.period.to_numpy()[k.clip(0)] == frames.period.to_numpy(), False)
    alive = (state != "__dead__") & same_period
    frames["owner"] = pd.Series(np.where(alive, state, None), dtype=object)
    frames["alive"] = alive
    events = pd.DataFrame({"t": otb.t, "period": otb.period, "team_id": otb.team_id,
                           "type": "OtherBallAction", "player_id": otb.player_id}).reset_index(drop=True)
    return dict(match_id=mid, frames=frames, xy=xy, players=players, events=events,
                home=meta["homeTeam"]["name"], away=meta["awayTeam"]["name"], date=meta["date"])


def load_match(mid: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{mid}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    m = _load_raw(mid)
    path.write_bytes(pickle.dumps(m))
    return m
