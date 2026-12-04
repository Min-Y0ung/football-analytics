"""Step 1. StatsBomb 360 pressure events with exPress labels (training and test data for xP).

Euro 2020, Euro 2024 and Leverkusen 23/24 train the model; World Cup 2022 is the test
set (14,504 presses, the same set as exPress).  Downloaded from StatsBomb open data.

python scripts/01_statsbomb_presses.py -> data/sb360_pressures.pkl
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opress.paths import DATA  # noqa: E402
from opress.sb360 import build  # noqa: E402


def main():
    df = build(DATA / "sb360_pressures.pkl")
    print(df.groupby("competition").label.agg(["size", "mean"]).round(3))


if __name__ == "__main__":
    main()
