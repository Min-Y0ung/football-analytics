"""Step 5. StatsBomb WC2022 pressure events placed on PFF tracking (step 4) -> press table.

Press frame: within +-1 s of the clock-mapped frame, the frame where the named presser is
closest to the ball.  Kept when that distance is < 5 m and the ball is tracked.
carrier = opponent closest to the ball.  label = StatsBomb (exPress) label.
since_loss = event-based 6-second context (step 2).
These analyst-tagged presses only test xP on tracking (step 6); they carry no score.

python scripts/05_statsbomb_presses_on_pff.py -> results/xp/presses_sb.pkl
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import DATA, RESULTS  # noqa: E402
from opress.pff import load_match  # noqa: E402

SNAP = 5  # frames (1 s at 5 Hz)
MAX_D = 5.0


def main():
    kp = pd.read_pickle(DATA / "sb_presses_on_pff.pkl")
    since = pd.read_pickle(DATA / "sb360_since.pkl").set_index("event_id").since_loss
    rows, drop = [], {"no_ball_or_presser": 0, "too_far": 0}
    for mid, g in kp.groupby("match_id"):
        m = load_match(mid)
        fr, xy, pl = m["frames"], m["xy"], m["players"]
        bx, by = fr.ball_x.to_numpy(), fr.ball_y.to_numpy()
        T = len(fr)
        team = pl.team_id.astype(str).to_numpy()
        for r in g.itertuples():
            j = int(r.named_presser) if r.name_sim > 0.6 else int(r.presser)
            ks = np.clip(np.arange(r.frame - SNAP, r.frame + SNAP + 1), 0, T - 1)
            ks = ks[fr.period.to_numpy()[ks] == r.period]
            d = np.hypot(xy[ks, j, 0] - bx[ks], xy[ks, j, 1] - by[ks])
            if len(d) == 0 or np.isnan(d).all():
                drop["no_ball_or_presser"] += 1
                continue
            k = int(ks[np.nanargmin(d)])
            if np.nanmin(d) > MAX_D:
                drop["too_far"] += 1
                continue
            opp = np.where((team != r.team_id) & ~np.isnan(xy[k, :, 0]))[0]
            c = int(opp[np.argmin(np.hypot(xy[k, opp, 0] - bx[k], xy[k, opp, 1] - by[k]))])
            rows.append(dict(match_id=mid, sb_event=r.sb_event, frame=k, period=int(r.period), t=float(fr.t.iat[k]),
                             team_id=r.team_id, presser=j, carrier=c, label=bool(r.label),
                             since_loss=float(since.get(r.sb_event, np.nan)), presser_ball=float(np.nanmin(d))))
    p = pd.DataFrame(rows)
    p["press"] = p.groupby("match_id").cumcount()
    p["press_uid"] = p.match_id + ":" + p.press.astype(str)
    (RESULTS / "xp").mkdir(parents=True, exist_ok=True)
    p.to_pickle(RESULTS / "xp" / "presses_sb.pkl")
    print(len(kp), "mapped ->", len(p), "kept", drop, "regain rate", round(p.label.mean(), 3),
          "since_loss missing", p.since_loss.isna().sum())


if __name__ == "__main__":
    main()
