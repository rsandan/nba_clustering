"""Next Man Up: the most similar players to any player, in any league.

Distance is Euclidean in the weighted, within-league z-space (features.py), so it
compares *style relative to league*. A college center's closest NBA comps are NBA
players who fill the same role in their league, not players of the same quality.

"Match %" makes distances readable. The yardstick is how close NBA players' realistic
comps are: for every NBA player, the distances to his 25 nearest NBA neighbors. A pair at
50% is as close as a typical top-25 comp; 90% is closer than 90% of them; 100% is closer
than any. (Measuring against *all* pairs of players was too easy a bar: nearly every
player's best comp beat 99% of random pairs, so the scale couldn't tell a near-clone
from a decent comp.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


NEIGHBORS = 25


class StyleIndex:
    def __init__(self, players: pd.DataFrame, Z: pd.DataFrame, reference: np.ndarray | None = None):
        """``players`` and ``Z`` row-aligned (all leagues stacked). ``reference``: the
        z-rows whose pairwise distances define Match % (default: every row)."""
        self.players = players.reset_index(drop=True)
        self.Z = Z.reset_index(drop=True).values
        ref = self.Z if reference is None else reference
        from sklearn.neighbors import NearestNeighbors
        k = min(NEIGHBORS + 1, len(ref))
        dist, _ = NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(ref)
        self._pair_d = np.sort(dist[:, 1:].ravel())       # drop each player's distance to himself

    def match_pct(self, d: np.ndarray) -> np.ndarray:
        return np.round(100 * (1 - np.searchsorted(self._pair_d, d) / len(self._pair_d)), 1)

    def find(self, name: str, league: str | None = None) -> int:
        p = self.players
        m = p["player"].str.lower() == name.lower()
        if league:
            m &= p["league"] == league
        if not m.any():
            m = p["player"].str.lower().str.contains(name.lower(), regex=False)
            if league:
                m &= p["league"] == league
        if not m.any():
            raise KeyError(f"No qualified player matching {name!r}" + (f" in {league}" if league else ""))
        return int(p[m].sort_values("mp", ascending=False).index[0])

    def next_man_up(self, name: str, league: str | None = None, pool: list[str] | None = None,
                    k: int = 5, exclude_team: bool = False, max_minutes_share: float | None = None) -> pd.DataFrame:
        """The ``k`` most similar players to ``name``.

        pool: leagues to search (default: same league as the player).
        exclude_team: skip his own teammates (for trade/replacement targets).
        max_minutes_share: only players who've played at most this share of the target's
            minutes (e.g. 0.6 to find cheaper/under-used versions of a starter)."""
        i = self.find(name, league)
        me = self.players.loc[i]
        pool = pool or [me["league"]]
        d = np.linalg.norm(self.Z - self.Z[i], axis=1)
        cand = self.players.assign(distance=d, match=self.match_pct(d))
        cand = cand[cand["league"].isin(pool) & (cand.index != i)]
        if exclude_team and me["league"] in pool:
            cand = cand[~((cand["league"] == me["league"]) & (cand["team"] == me["team"]))]
        if max_minutes_share is not None:
            share = cand["mp"] / cand["g"].clip(lower=1) / (me["mp"] / max(me["g"], 1))
            cand = cand[share <= max_minutes_share]
        cols = [c for c in ["player", "team", "league", "season", "archetype", "mpg", "ppg", "rpg", "apg",
                            "match"] if c in cand]
        return cand.nsmallest(k, "distance")[cols].reset_index(drop=True)
