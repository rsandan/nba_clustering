"""NBA archetypes, learned once and applied to every league.

* **Where archetypes come from:** k-means on NBA player-seasons, pooling this season's
  qualified players with last season's full 82-game sample (751 player-seasons). Twenty
  games of 2026-27 alone gave unstable clusters (bootstrap ARI 0.45 at k = 8).
* **How many:** k = 7. On the pooled data a diagonal Gaussian mixture's BIC is lowest at 7
  (k = 6-9 are close) and bootstrap stability is ~0.6. Silhouette is low at every k
  (0.11-0.17): playing styles are a continuum, not islands. So archetypes are a
  vocabulary, and player-to-player similarity (similarity.py) does the real work.
* **Names are data-driven and reproducible:** each name is a direction in feature space
  (e.g. Rim Protector = more blocks and rebounds, fewer threes). Centroids are matched to
  names with the Hungarian algorithm, so a refit with new data relabels itself.
* **Other leagues:** WNBA, G League and NCAA players are standardized within their own
  league and assigned to the nearest NBA archetype: "plays like an NBA Stretch Big,
  relative to his league", not "is as good as one".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .features import FEATURES, WEIGHTS

K = 7
SEED = 42

# Each archetype as a direction in (unweighted) z-space. +1 more of it, -1 less of it.
TEMPLATES: dict[str, dict[str, float]] = {
    "Rim Protector":    {"blk36": 1, "trb36": 1, "three_rate": -1, "ft_rate": .5, "ts": .5},
    "Stretch Big":      {"trb36": .8, "blk36": .5, "three_rate": .4, "fga36": -.5, "ast36": -.8},
    "Interior Hub":     {"fga36": 1, "ast36": .8, "trb36": .8, "ft_rate": .8, "three_rate": -.8},
    "Shot Creator":     {"fga36": 1, "ast36": .6, "ts": .8, "fg3_pct": .8, "ft_pct": .8, "pf36": -.3},
    "Volume Playmaker": {"ast36": 1, "tov36": 1, "fga36": .6, "ts": -1, "fg3_pct": -.6, "trb36": -.5},
    "Spot-up Shooter":  {"three_rate": 1, "fg3_pct": .8, "tov36": -1, "fga36": -.3, "trb36": -.5},
    "Defensive Wing":   {"stl36": 1, "ts": -.8, "fga36": -.6, "three_rate": .4, "fg3_pct": -.5},
}
BLURB = {
    "Rim Protector": "Protects the rim and rebounds; rarely shoots threes; scores efficiently near the basket.",
    "Stretch Big": "Frontcourt size stats with enough shooting to space the floor; low usage.",
    "Interior Hub": "High-usage forward or big who creates, rebounds and gets to the line, mostly inside the arc.",
    "Shot Creator": "High-usage guard or wing who scores efficiently at all three levels and makes plays.",
    "Volume Playmaker": "Runs the offense with lots of assists and turnovers; efficiency still developing.",
    "Spot-up Shooter": "Lives behind the arc, takes care of the ball, plays off others.",
    "Defensive Wing": "Low-usage perimeter defender who gets steals; the jumper comes and goes.",
}
COLORS = {"Shot Creator": "#2563eb", "Volume Playmaker": "#7c3aed", "Spot-up Shooter": "#0891b2",
          "Defensive Wing": "#16a34a", "Interior Hub": "#ea580c", "Stretch Big": "#ca8a04",
          "Rim Protector": "#dc2626"}


def select_k(X: np.ndarray, ks=range(3, 13), boots: int = 25, seed: int = 0) -> pd.DataFrame:
    """The evidence for k: silhouette, Calinski-Harabasz, GMM BIC, bootstrap stability."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=30, random_state=SEED).fit(X)
        bic = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=SEED).fit(X).bic(X)
        aris = [adjusted_rand_score(km.labels_, KMeans(k, n_init=10, random_state=b)
                                    .fit(X[rng.choice(len(X), len(X))]).predict(X)) for b in range(boots)]
        rows.append({"k": k, "silhouette": silhouette_score(X, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(X, km.labels_), "gmm_bic": bic,
                     "bootstrap_ari": float(np.mean(aris)), "bootstrap_ari_sd": float(np.std(aris))})
    return pd.DataFrame(rows)


@dataclass
class Archetypes:
    km: KMeans
    names: list[str]                  # by cluster index

    @property
    def centroids(self) -> pd.DataFrame:
        c = pd.DataFrame(self.km.cluster_centers_, columns=FEATURES) / pd.Series(WEIGHTS)
        c.index = self.names
        return c

    def assign(self, Z: pd.DataFrame) -> pd.DataFrame:
        """Archetype, runner-up and a 0-1 'fit' (1 = squarely in, ~0 = halfway to the next)."""
        d = np.linalg.norm(Z.values[:, None, :] - self.km.cluster_centers_[None, :, :], axis=2)
        order = np.argsort(d, axis=1)
        best, second = order[:, 0], order[:, 1]
        d1, d2 = d[np.arange(len(d)), best], d[np.arange(len(d)), second]
        fit = 1 - d1 / np.maximum(d2, 1e-9)            # 0 when equidistant
        names = np.array(self.names)
        return pd.DataFrame({"archetype": names[best], "runner_up": names[second],
                             "fit": np.clip(fit * 2, 0, 1).round(2),
                             "hybrid": fit < 0.12}, index=Z.index)


def name_clusters(centroids_unweighted: np.ndarray) -> list[str]:
    names = list(TEMPLATES)
    T = np.array([[TEMPLATES[n].get(f, 0.0) for f in FEATURES] for n in names])
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    score = centroids_unweighted @ T.T                  # clusters x names
    rows, cols = linear_sum_assignment(-score)
    out = [""] * len(centroids_unweighted)
    for r, c in zip(rows, cols):
        out[r] = names[c]
    return out


def fit_archetypes(Z_pool: pd.DataFrame, k: int = K) -> Archetypes:
    km = KMeans(k, n_init=100, random_state=SEED).fit(Z_pool.values)
    unweighted = km.cluster_centers_ / np.array([WEIGHTS[f] for f in FEATURES])
    return Archetypes(km, name_clusters(unweighted))
