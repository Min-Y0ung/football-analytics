"""Small statistics helpers."""
from __future__ import annotations

import numpy as np
from scipy import stats


def delong(y, p1, p2):
    """DeLong test for two correlated AUCs (Sun & Xu 2014 fast version).
    Returns (AUC2 - AUC1, z, two-sided p)."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    m, n = len(pos), len(neg)

    def comps(p):
        allr = stats.rankdata(p)
        rp = stats.rankdata(p[pos])
        rn = stats.rankdata(p[neg])
        v10 = (allr[pos] - rp) / n
        v01 = 1 - (allr[neg] - rn) / m
        return v10, v01, v10.mean()

    a10, a01, auc1 = comps(np.asarray(p1))
    b10, b01, auc2 = comps(np.asarray(p2))
    s10 = np.cov(np.vstack([a10, b10]))
    s01 = np.cov(np.vstack([a01, b01]))
    S = s10 / m + s01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (auc2 - auc1) / np.sqrt(var)
    return float(auc2 - auc1), float(z), float(2 * stats.norm.sf(abs(z)))
