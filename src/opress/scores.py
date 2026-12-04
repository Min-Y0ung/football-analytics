"""Load the per-row credits of both scores, adjusted by line x zone.

press        one row per (press, off-ball teammate), linear ghost; value in goals
             (credit x zone weight) minus the mean of the player's line in that zone.
positioning  one row per (defending second, outfield defender); Shapley and one-at-a-time
             OBSO credit minus the line x ball-zone mean.
The adjustment removes "defenders deep in their own box always score high": a player is
compared with others in the same line and the same part of the pitch.
"""
from __future__ import annotations

import pickle

import pandas as pd

from .paths import OBSO_PARAMS, RESULTS
from .zones import BANDS, ZONES


def press_rows() -> pd.DataFrame:
    x = pd.read_pickle(RESULTS / "press" / "credits.pkl")
    x = x[x.ghost == "linear"].copy()
    x["player_id"] = x.player_id.astype(str)
    x["press_score"] = x.xp_val - x.groupby(["line", "zone"]).xp_val.transform("mean")
    return x


def positioning_files(params: str = OBSO_PARAMS):
    return sorted((RESULTS / "positioning" / params).glob("*.pkl"))


def positioning_rows(params: str = OBSO_PARAMS) -> pd.DataFrame:
    o = pd.concat([pickle.loads(f.read_bytes())["credits"] for f in positioning_files(params)], ignore_index=True)
    o["zone"] = pd.cut(o.ball_x, BANDS, labels=ZONES).astype(str)
    for col in ("obso_single", "obso_shap"):
        o[col + "_lz"] = o[col] - o.groupby(["line", "zone"])[col].transform("mean")
    return o


def positioning_frames(params: str = OBSO_PARAMS) -> pd.DataFrame:
    return pd.concat([pickle.loads(f.read_bytes())["frames"] for f in positioning_files(params)], ignore_index=True)
