"""Where data and results live, and the two choices the final scores rest on."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

XP_KIND = "base_t"     # xP model behind the press score (most reliable credit, README)
OBSO_PARAMS = "paper"  # Spearman 2018 values; "fitted" = DFL fit (predicts shots slightly worse)
SEEDS = (0, 1, 2)
