"""Line (DEF / MID / FWD) from where a player actually stood, per match and half.

The roster label is fixed for the match and misses role changes: a winger used as a
wing-back in a back five (Mitoma against Germany and Spain) stays "LW".  Here, in the
frames where the player's team is out of possession (oriented, defending -52.5):
  mean depth x of each outfield player present in >= MIN_SHARE of those frames;
  DEF = among the 5 deepest and within GAP m of the deepest player;
  FWD = among the 3 most advanced and within GAP m of the most advanced, and not DEF;
  MID = the rest.  Players with too few frames keep the roster line.
GAP = 7 m was set from typical back-line spread, before looking at any score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dfl import attack_dir
from .paths import RESULTS
from .pff import load_match, match_ids
from .zones import LINE, positions

GAP = 7.0
MIN_SHARE = 0.3
PATH = RESULTS / "lines.pkl"


def match_lines(mid: str) -> list[dict]:
    m = load_match(mid)
    fr, xy, pl = m["frames"], m["xy"], m["players"]
    dirs = attack_dir(m)
    roster = positions(mid)
    out = []
    for per in (1, 2):
        for tid in pl.team_id.unique():
            idx = np.where((fr.period == per).to_numpy() & fr.alive.to_numpy() & fr.owner.notna().to_numpy()
                           & (fr.owner != tid).to_numpy())[0]
            cols = np.where(((pl.team_id == tid) & ~pl.gk).to_numpy())[0]
            if not len(idx):
                continue
            P = xy[idx][:, cols, 0] * dirs[(tid, per)]
            share = (~np.isnan(P)).mean(0)
            with np.errstate(all="ignore"):
                depth = pd.Series(np.nanmean(np.where(share >= MIN_SHARE, P, np.nan), 0), index=cols)
            ok = depth.dropna().sort_values()
            dmin, dmax = (ok.iloc[0], ok.iloc[-1]) if len(ok) else (np.nan, np.nan)
            for r, (c, x) in enumerate(ok.items()):
                if r < 5 and x <= dmin + GAP:
                    line = "DEF"
                elif r >= len(ok) - 3 and x >= dmax - GAP:
                    line = "FWD"
                else:
                    line = "MID"
                out.append(dict(match_id=mid, player_id=str(pl.player_id.iat[c]), period=per, line=line,
                                roster=LINE.get(roster.get(pl.player_id.iat[c]), "MID"), depth=float(x)))
    return out


def actual_lines() -> pd.DataFrame:
    if PATH.exists():
        return pd.read_pickle(PATH)
    from multiprocessing import get_context
    with get_context("fork").Pool(6) as p:
        rows = [r for part in p.map(match_lines, match_ids()) for r in part]
    df = pd.DataFrame(rows)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(PATH)
    return df
