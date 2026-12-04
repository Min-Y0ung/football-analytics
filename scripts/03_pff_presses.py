"""Step 3. Presses detected on the 64 PFF World Cup 2022 tracking matches.

A press starts when a defender enters 4.6 m of the ball carrier while closing in
(press.detect_presses).  label = the pressing team makes an on-ball action within 5 s
(exPress).  These presses carry the press score (step 7).

python scripts/03_pff_presses.py [--workers 6] -> results/presses/<match>.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.credit import minutes_played  # noqa: E402
from opress.paths import RESULTS  # noqa: E402
from opress.pff import load_match, match_ids  # noqa: E402
from opress.press import detect_presses  # noqa: E402

OUT = RESULTS / "presses"


def run(mid):
    path = OUT / f"{mid}.pkl"
    if path.exists():
        return mid, "cached"
    m = load_match(mid)
    pr = detect_presses(m).assign(match_id=mid)
    pl = m["players"]
    mins = pd.DataFrame({"player_id": pl.player_id, "name": pl.name, "team": pl.team, "minutes": minutes_played(m)})
    path.write_bytes(pickle.dumps({"presses": pr, "minutes": mins}))
    return mid, f"{len(pr)} presses"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        for mid, msg in p.imap_unordered(run, a.only or match_ids()):
            print(mid, msg, flush=True)


if __name__ == "__main__":
    main()
