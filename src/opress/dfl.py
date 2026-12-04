"""Load DFL open tracking + event data (Bassek et al. 2025) via kloppy.

Output per match (cached as pickle):
  frames : DataFrame [t, period, ball_x, ball_y, owner, alive]   (5 Hz)
  xy     : float array [T, P, 2] in metres, centre origin, y up (NaN = not on pitch)
  players: DataFrame [player_id, name, team_id, team, jersey, gk]
  events : DataFrame [t, period, team_id, type]
Coordinates are raw orientation (teams swap halves); use attack_dir() to orient.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MATCH_IDS = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
CACHE = Path(__file__).resolve().parents[2] / "data" / "dfl"
L, W = 105.0, 68.0
HZ = 5


def _load_raw(match_id: str) -> dict:
    from kloppy import sportec

    tr = sportec.load_open_tracking_data(match_id=match_id, sample_rate=HZ / 25)
    ev = sportec.load_open_event_data(match_id=match_id)

    players = []
    for team in tr.metadata.teams:
        for p in team.players:
            pos = str(p.starting_position or "")
            players.append(
                dict(
                    player_id=p.player_id,
                    name=p.name,
                    team_id=team.team_id,
                    team=team.name,
                    jersey=p.jersey_no,
                    gk="Goalkeeper" in pos or pos in ("GK", "TW"),
                )
            )
    players = pd.DataFrame(players)
    pid_index = {pid: i for i, pid in enumerate(players.player_id)}

    T = len(tr.records)
    xy = np.full((T, len(players), 2), np.nan, dtype=np.float32)
    rows = []
    for k, f in enumerate(tr.records):
        b = f.ball_coordinates
        rows.append(
            (
                f.timestamp.total_seconds(),
                f.period.id,
                np.nan if b is None else (b.x - 0.5) * L,
                np.nan if b is None else (0.5 - b.y) * W,
                None if f.ball_owning_team is None else f.ball_owning_team.team_id,
                str(f.ball_state) .endswith("ALIVE") if f.ball_state is not None else True,
            )
        )
        for p, pdata in f.players_data.items():
            c = pdata.coordinates
            if c is None:
                continue
            j = pid_index[p.player_id]
            xy[k, j, 0] = (c.x - 0.5) * L
            xy[k, j, 1] = (0.5 - c.y) * W
    frames = pd.DataFrame(rows, columns=["t", "period", "ball_x", "ball_y", "owner", "alive"])

    events = pd.DataFrame(
        [
            (
                e.timestamp.total_seconds(),
                e.period.id,
                None if e.team is None else e.team.team_id,
                e.event_name,
                None if e.player is None else e.player.player_id,
            )
            for e in ev.records
        ],
        columns=["t", "period", "team_id", "type", "player_id"],
    )
    return dict(match_id=match_id, frames=frames, xy=xy, players=players, events=events,
                home=tr.metadata.teams[0].name, away=tr.metadata.teams[1].name)


def load_match(match_id: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{match_id}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    m = _load_raw(match_id)
    path.write_bytes(pickle.dumps(m))
    return m


def attack_dir(m: dict) -> dict:
    """{(team_id, period): +1/-1}: direction the team attacks (from its keeper side)."""
    out = {}
    pl = m["players"]
    for per in m["frames"].period.unique():
        idx = (m["frames"].period == per).to_numpy()
        for team_id in pl.team_id.unique():
            cols = np.where((pl.team_id == team_id).to_numpy())[0]
            mean_x = np.nanmean(m["xy"][idx][:, cols, 0])
            gk = np.where(((pl.team_id == team_id) & pl.gk).to_numpy())[0]
            gx = np.nanmean(m["xy"][idx][:, gk, 0]) if len(gk) else mean_x
            out[(team_id, per)] = 1.0 if gx < 0 else -1.0
    return out
