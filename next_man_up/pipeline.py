"""Run the whole analysis from raw data: one call, used by the notebook and scripts/build.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features as F, model as M
from .similarity import StyleIndex

ORDER = ["NBA", "G League", "WNBA", "NCAA Men", "NCAA Women"]


@dataclass
class Results:
    players: pd.DataFrame            # every qualified player, all leagues, + archetype + map coords
    Z: pd.DataFrame                  # row-aligned weighted z-features
    arche: M.Archetypes
    index: StyleIndex
    k_evidence: pd.DataFrame
    nba_prev: pd.DataFrame           # last season's qualified NBA players with archetypes
    raw: dict = field(default_factory=dict)
    umap: object = None


def _per_game(p: pd.DataFrame) -> pd.DataFrame:
    g = p["g"].clip(lower=1)
    return p.assign(mpg=(p["mp"] / g).round(1), ppg=(p["pts"] / g).round(1),
                    rpg=(p["trb"] / g).round(1), apg=(p["ast"] / g).round(1))


def run(raw_dir: str | Path, with_umap: bool = True, k_evidence: bool = True) -> Results:
    raw = data.load_all(raw_dir)
    parts, zs = [], []
    for lg in ORDER:
        p, z = F.standardize(raw[lg], lg)
        parts.append(p)
        zs.append(z)
    prev_p, prev_z = F.standardize(raw["NBA prev"], "NBA")

    pool = pd.concat([zs[0], prev_z], ignore_index=True)
    arche = M.fit_archetypes(pool)
    evidence = M.select_k(pool.values) if k_evidence else pd.DataFrame()

    players = pd.concat(parts, ignore_index=True)
    Z = pd.concat(zs, ignore_index=True)
    players = pd.concat([players, arche.assign(Z)], axis=1)
    players = _per_game(players)
    prev_p = _per_game(pd.concat([prev_p, arche.assign(prev_z)], axis=1))

    index = StyleIndex(players, Z, reference=zs[0].values)
    um = None
    if with_umap:
        import umap
        um = umap.UMAP(n_neighbors=20, min_dist=0.35, random_state=M.SEED).fit(pool.values)
        xy = um.transform(Z.values)
        players["x"], players["y"] = xy[:, 0], xy[:, 1]
    return Results(players, Z, arche, index, evidence, prev_p, raw, um)


# ------------------------------------------------------------------ analyses
def league_mix(res: Results) -> pd.DataFrame:
    """Share of each league's qualified players in each archetype."""
    t = pd.crosstab(res.players["league"], res.players["archetype"], normalize="index").mul(100).round(1)
    return t.reindex(index=ORDER, columns=list(M.TEMPLATES)).fillna(0)


def role_changes(res: Results, min_fit: float = 0.25) -> pd.DataFrame:
    """NBA players whose archetype changed from 2025-26 to 2026-27 (both seasons qualified,
    and squarely in both archetypes, so it isn't just a borderline flip)."""
    cur = res.players[res.players["league"] == "NBA"]
    m = cur.merge(res.nba_prev, on="pid", suffixes=("", "_prev"))
    ch = m[(m["archetype"] != m["archetype_prev"]) & (m["fit"] >= min_fit) & (m["fit_prev"] >= min_fit)]
    out = ch[["player", "team", "archetype_prev", "archetype", "fga36_prev", "fga36", "three_rate_prev",
              "three_rate", "ast36_prev", "ast36"]].copy()
    out["moved"] = out["archetype_prev"] + " → " + out["archetype"]
    return out.sort_values("player").reset_index(drop=True)


def position_check(res: Results) -> pd.DataFrame:
    """Sanity check: archetypes vs listed positions (NBA)."""
    nba = res.players[res.players["league"] == "NBA"]
    pos = nba["pos"].str.split("-").str[0]
    return pd.crosstab(nba["archetype"], pos).reindex(columns=["PG", "SG", "SF", "PF", "C"]).fillna(0).astype(int)


def game_score(p: pd.DataFrame) -> pd.Series:
    """Hollinger's Game Score on season totals."""
    return (p["pts"] + 0.4 * p["fgm"] - 0.7 * p["fga"] - 0.4 * (p["fta"] - p["ftm"]) + 0.4 * p["trb"]
            + p["stl"] + 0.7 * p["ast"] + 0.7 * p["blk"] - 0.4 * p["pf"] - p["tov"])


def prospects(res: Results, league: str = "NCAA Men", n: int = 15, min_mpg: float = 24) -> pd.DataFrame:
    """The league's most productive players so far by Hollinger's Game Score per 36 minutes
    (rebounds weighted 0.4, the average of his offensive/defensive weights, since the
    college feed has no split), with their archetype and three closest pro comps."""
    p = res.players[(res.players["league"] == league) & (res.players["mpg"] >= min_mpg)].copy()
    p["gmsc36"] = game_score(p) / p["mp"] * 36
    top = p.nlargest(n, "gmsc36")
    target = "NBA" if league in ("NCAA Men", "G League") else "WNBA"
    rows = []
    for i, r in top.iterrows():
        comps = res.index.next_man_up(r["player"], league=league, pool=[target], k=3)
        rows.append({"player": r["player"], "team": r["team"], "ppg": r["ppg"], "rpg": r["rpg"], "apg": r["apg"],
                     "GmSc/36": round(r["gmsc36"], 1),
                     "archetype": r["archetype"],
                     f"closest {target} comps": ", ".join(f"{c.player} ({c.match:.0f}%)" for c in comps.itertuples())})
    return pd.DataFrame(rows)


def replaceability(res: Results, min_mpg: float = 28) -> pd.DataFrame:
    """For every NBA regular (28+ minutes), his best style match on another NBA team.
    Low = nobody else does what he does (no ready-made next man up); high = there are
    near-copies around the league."""
    nba = res.players[(res.players["league"] == "NBA") & (res.players["mpg"] >= min_mpg)]
    rows = []
    for r in nba.itertuples():
        best = res.index.next_man_up(r.player, league="NBA", k=1, exclude_team=True)
        rows.append({"player": r.player, "team": r.team, "archetype": r.archetype, "mpg": r.mpg,
                     "closest_elsewhere": best.iloc[0]["player"], "match": best.iloc[0]["match"]})
    return pd.DataFrame(rows).sort_values("match").reset_index(drop=True)
