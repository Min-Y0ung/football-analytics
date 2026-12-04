"""Step 11. Two separate 10-point ratings (press quality, defensive positioning).

They are reported side by side and never combined with weights.
Player score x = mean of the player's rows (line x zone adjusted, opress.scores).
Empirical-Bayes shrinkage: sampling variance s^2 = pooled row variance / n rows,
tau^2 = var(x) - mean(s^2), shrunk = B x with B = tau^2 / (tau^2 + s^2), so players with
few rows are pulled toward the average.  Rating = MU + SD * shrunk / sd(shrunk), clipped
to 3..10.  MU = 6.8 and SD = 0.6 are placeholders until a real rating scale is chosen.
Players with >= 180 minutes.

python scripts/11_ratings.py -> results/ratings/{press,positioning,both}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import RESULTS  # noqa: E402
from opress.scores import positioning_rows, press_rows  # noqa: E402

OUT = RESULTS / "ratings"
MU, SD = 6.8, 0.6


def rate(c, col):
    mn = c.groupby(["match_id", "player_id"]).minutes.first().groupby("player_id").sum()
    t = c.groupby("player_id").agg(name=("name", "first"), team=("team", "first"), line=("line", "first"),
                                   n=(col, "size"), x=(col, "mean"))
    t["minutes"] = mn
    t = t[t.minutes >= 180].copy()
    t["s2"] = c[col].var() / t.n
    tau2 = max(t.x.var() - t.s2.mean(), 1e-15)
    t["B"] = tau2 / (tau2 + t.s2)
    t["shrunk"] = t.B * t.x
    t["rating"] = (MU + SD * t.shrunk / t.shrunk.std()).clip(3, 10).round(1)
    t["rank"] = t.shrunk.rank(ascending=False).astype(int)
    return t.sort_values("rank")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = rate(press_rows(), "press_score")
    b = rate(positioning_rows(), "obso_shap_lz")
    a.to_csv(OUT / "press.csv")
    b.to_csv(OUT / "positioning.csv")
    both = a[["name", "team", "line", "rating"]].join(b[["rating"]], rsuffix="_pos", how="inner")
    both.rename(columns={"rating": "press", "rating_pos": "positioning"}).to_csv(OUT / "both.csv")
    print("press top 10\n", a.head(10)[["name", "team", "line", "rating"]].to_string())
    print("positioning top 10\n", b.head(10)[["name", "team", "line", "rating"]].to_string())
    print("mean shrinkage B press %.2f positioning %.2f" % (a.B.mean(), b.B.mean()))


if __name__ == "__main__":
    main()
