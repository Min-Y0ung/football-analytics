"""Load the per-row credits of both scores, adjusted by line x zone.

press        one row per (press, off-ball teammate), linear ghost; value in goals
             (credit x zone weight) minus the mean of the player's line in that zone.
             Only presses before the opponent reaches our defensive third (PRESS_ZONES):
             the press score is about pressing the build-up; deep defending is the
             positioning score's job.
positioning  one row per (defending second, outfield defender); Shapley and one-at-a-time
             OBSO credit minus the line x ball-zone mean.
The adjustment removes "defenders deep in their own box always score high": a player is
compared with others in the same line and the same part of the pitch.  The line is the
roster label, except that a player who stood in the back line in that half (opress.lines)
counts as DEF, so a winger used as a wing-back is compared with defenders.
"""
from __future__ import annotations

import pickle

import pandas as pd

from .lines import actual_lines
from .paths import OBSO_PARAMS, RESULTS
from .zones import BANDS, ZONES


def _relabel(df: pd.DataFrame) -> pd.DataFrame:
    """Roster line, except that a player who stood in the back line in that half counts as DEF."""
    L = actual_lines().set_index(["match_id", "player_id", "period"]).line
    key = pd.MultiIndex.from_arrays([df.match_id.astype(str), df.player_id.astype(str), df.period.astype(int)])
    df["roster_line"] = df.line
    act = pd.Series(L.reindex(key).to_numpy(), index=df.index)
    df["line"] = df.line.where(act != "DEF", "DEF")  # only move players who stood in the back line
    return df


PRESS_ZONES = ("own half", "opp half", "opp third", "opp box area")  # not own third / own box area


def press_rows() -> pd.DataFrame:
    x = pd.read_pickle(RESULTS / "press" / "credits.pkl")
    x = x[(x.ghost == "linear") & x.zone.isin(PRESS_ZONES)].copy()
    x["player_id"] = x.player_id.astype(str)
    per = pd.read_pickle(RESULTS / "press" / "presses.pkl").set_index("press_uid").period
    x["period"] = x.press_uid.map(per).astype(int)
    x = _relabel(x)
    x["press_score"] = x.xp_val - x.groupby(["line", "zone"]).xp_val.transform("mean")
    return x


def positioning_files(params: str = OBSO_PARAMS):
    return sorted((RESULTS / "positioning" / params).glob("*.pkl"))


def positioning_rows(params: str = OBSO_PARAMS) -> pd.DataFrame:
    parts = []
    for f in positioning_files(params):
        d = pickle.loads(f.read_bytes())
        parts.append(d["credits"].assign(period=d["credits"].frame.map(d["frames"].set_index("frame").period)))
    o = _relabel(pd.concat(parts, ignore_index=True))
    o["zone"] = pd.cut(o.ball_x, BANDS, labels=ZONES).astype(str)
    for col in ("obso_single", "obso_shap"):
        o[col + "_lz"] = o[col] - o.groupby(["line", "zone"])[col].transform("mean")
    return o


def positioning_frames(params: str = OBSO_PARAMS) -> pd.DataFrame:
    return pd.concat([pickle.loads(f.read_bytes())["frames"] for f in positioning_files(params)], ignore_index=True)
