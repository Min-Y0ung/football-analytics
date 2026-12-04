"""xP model (exPress): P(regain within 5 s | press frame), gradient boosting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .features import featurize

TRAIN = ("euro2020", "euro2024", "lev2324")
TEST = ("wc2022",)


def sb_matrix(df: pd.DataFrame, kind: str) -> np.ndarray:
    rows = []
    for r in df.itertuples():
        pl = np.array([(x, y) for x, y, mate, keeper in r.players if not keeper]).reshape(-1, 2)
        is_mate = np.array([mate for x, y, mate, keeper in r.players if not keeper], dtype=bool)
        rows.append(featurize((r.press_x, r.press_y), pl[is_mate], pl[~is_mate], kind))
    return np.vstack(rows)


def make_model(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        random_state=seed,
    )


def scores(y, p) -> dict:
    return dict(n=len(y), base_rate=float(np.mean(y)), auc=roc_auc_score(y, p),
                logloss=log_loss(y, p), brier=brier_score_loss(y, p))
