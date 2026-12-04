"""Pre-press context features (6-second rule): appended to the xP feature vector."""
from __future__ import annotations

import numpy as np

CTX_NAMES = ["since_loss", "since_le3", "since_le6"]


def ctx_features(since) -> np.ndarray:
    s = np.asarray(since, float).reshape(-1)
    return np.column_stack([np.minimum(s, 30.0), s <= 3, s <= 6]).astype(float)
