"""Counterfactual ("ghost") positions: where would an ordinary player in j's role have been?

linear  centroid of j's teammates + a_j + B_j @ ball, least squares over the match
        (positional discipline given ball and team shape; press.fit_ghosts).
        Used for both scores.
man     for a defender who was marking an attacker 2 s earlier: the attacker's position
        + the median offset of ordinary markers in similar situations (marking.py);
        linear otherwise.  Kept as a comparison for the press score.

All positions are in the defending team's orientation (attacks +x).
"""
from __future__ import annotations

from .press import fit_ghosts, ghost_position


class LinearGhost:
    name = "linear"

    def __init__(self, m):
        self.coef = fit_ghosts(m)

    def position(self, p, j, xy, team_mask, ball):
        coef = self.coef.get((j, p.period))
        if coef is None:
            return None
        return ghost_position(coef, xy, team_mask, j, ball)


def make_ghost(kind: str, m):
    if kind == "linear":
        return LinearGhost(m)
    if kind == "man":
        from .marking import ManGhost

        return ManGhost(m)
    raise ValueError(kind)
