"""Style features: how a player plays, not how much he plays or how good his league is.

Design choices (each fixes something in the 2024 version):

* **Per-36-minute rates, not per-game averages.** Per-game numbers mostly measure
  minutes, so the old clusters split starters from bench players. Per-36 rates
  describe what a player does while he's on the floor.
* **Shot profile + efficiency.** 3-point rate (3PA/FGA) and free-throw rate (FTA/FGA)
  say *where* a player scores; true shooting says how well.
* **Shrunk percentages.** 3P% on 20 attempts is mostly noise. Each percentage is pulled
  toward the league average by a prior worth ``PRIOR_ATTEMPTS`` attempts (an empirical
  Bayes beta-binomial estimate), so small samples land near average instead of at 0% or 60%.
* **Log rates for skewed stats.** Blocks, steals, assists etc. are right-skewed; a log
  keeps one elite shot-blocker from defining a whole axis.
* **Standardized within each league.** A z-score says how a player compares with his own
  league, so a college center and an NBA center line up even though college pace, rim
  size rules and talent differ. That is what makes cross-league comps possible.

Only stats every source has are used (ESPN's college feed has no offensive/defensive
rebound split, so total rebounds it is).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RATES = ["fga", "ast", "tov", "trb", "stl", "blk", "pf"]          # per 36 minutes
FEATURES = ["fga36", "ast36", "tov36", "trb36", "stl36", "blk36", "pf36",
            "three_rate", "ft_rate", "ts", "fg3_pct", "ft_pct"]
LABELS = {"fga36": "Shot volume (FGA/36)", "ast36": "Assists/36", "tov36": "Turnovers/36",
          "trb36": "Rebounds/36", "stl36": "Steals/36", "blk36": "Blocks/36", "pf36": "Fouls/36",
          "three_rate": "3-point rate", "ft_rate": "Free-throw rate", "ts": "True shooting",
          "fg3_pct": "3P% (shrunk)", "ft_pct": "FT% (shrunk)"}
LOGGED = {"fga36", "ast36", "tov36", "trb36", "stl36", "blk36", "pf36"}
# Fouls say little about style and are noisy; they count half.
WEIGHTS = {f: 1.0 for f in FEATURES} | {"pf36": 0.5}
PRIOR_ATTEMPTS = {"ts": 100.0, "fg3_pct": 60.0, "ft_pct": 40.0}

# Minimum sample to be clustered, by league (season context in data.SEASONS).
MIN_MINUTES = {"NBA": 200, "WNBA": 250, "G League": 250, "NCAA Men": 120, "NCAA Women": 120}
MIN_GAMES = {"NBA": 8, "WNBA": 10, "G League": 10, "NCAA Men": 5, "NCAA Women": 5}


def shrink(makes: pd.Series, attempts: pd.Series, prior_mean: float, prior_n: float) -> pd.Series:
    """Beta-binomial posterior mean: (makes + n0*p0) / (attempts + n0)."""
    return (makes + prior_n * prior_mean) / (attempts + prior_n)


def qualify(df: pd.DataFrame, league: str) -> pd.Series:
    return (df["mp"] >= MIN_MINUTES[league]) & (df["g"] >= MIN_GAMES[league]) & (df["fga"] > 0)


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Unstandardized features for one league (rates, shot profile, shrunk percentages).
    Priors come from the league's own qualified players."""
    out = pd.DataFrame(index=df.index)
    for r in RATES:
        out[f"{r}36"] = df[r] / df["mp"] * 36
    out["three_rate"] = (df["fg3a"] / df["fga"]).fillna(0)
    out["ft_rate"] = (df["fta"] / df["fga"]).fillna(0)
    tsa = df["fga"] + 0.44 * df["fta"]
    lg_ts = df["pts"].sum() / (2 * tsa.sum())
    out["ts"] = shrink(df["pts"] / 2, tsa, lg_ts, PRIOR_ATTEMPTS["ts"])
    lg3 = df["fg3m"].sum() / max(df["fg3a"].sum(), 1)
    out["fg3_pct"] = shrink(df["fg3m"], df["fg3a"], lg3, PRIOR_ATTEMPTS["fg3_pct"])
    lgft = df["ftm"].sum() / max(df["fta"].sum(), 1)
    out["ft_pct"] = shrink(df["ftm"], df["fta"], lgft, PRIOR_ATTEMPTS["ft_pct"])
    return out[FEATURES]


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    x = raw.copy()
    for f in LOGGED:
        x[f] = np.log1p(x[f])
    return x


def standardize(df: pd.DataFrame, league: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(players, z-features) for one league's qualified players.

    Returns the qualified rows with their raw features attached, and the weighted
    within-league z-scores used for clustering and similarity."""
    q = df[qualify(df, league)].copy()
    raw = raw_features(q)
    x = transform(raw)
    z = (x - x.mean()) / x.std(ddof=0).replace(0, 1)
    z = z * pd.Series(WEIGHTS)
    players = pd.concat([q.reset_index(drop=True), raw.reset_index(drop=True)], axis=1)
    return players, z.reset_index(drop=True)


def describe_z(z_row: pd.Series, top: int = 3) -> str:
    """'High: Blocks/36, Rebounds/36 · Low: 3-point rate' from a z-profile."""
    s = z_row / pd.Series(WEIGHTS)
    hi = [LABELS[f] for f in s.sort_values(ascending=False).index[:top] if s[f] > 0.5]
    lo = [LABELS[f] for f in s.sort_values().index[:2] if s[f] < -0.5]
    parts = []
    if hi:
        parts.append("High: " + ", ".join(hi))
    if lo:
        parts.append("Low: " + ", ".join(lo))
    return " · ".join(parts) or "Balanced"
