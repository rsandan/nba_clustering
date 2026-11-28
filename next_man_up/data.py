"""Load each source into one schema: one row per player-season, season totals.

Schema: player, team, pos, league, season, source, g, mp, fgm, fga, fg3m, fg3a, ftm, fta,
trb, ast, stl, blk, tov, pf, pts (+ orb/drb where the source has them).

Every league has its own quirks, handled here so nothing downstream needs to know:
* Basketball-Reference lists traded players once per team plus a combined row
  ("2TM", "3TM"); we keep the combined row.
* ESPN's college feed includes non-Division I opponents who appear in one box score;
  they fall out at the minutes filter (see features.qualify).
* G League comes from the league's own stats API (2025-26: this season's regular
  season hadn't started when the data was pulled).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

COUNTS = ["g", "mp", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "trb", "ast", "stl", "blk", "tov", "pf", "pts"]
LEAGUES = ["NBA", "WNBA", "G League", "NCAA Men", "NCAA Women"]
SEASONS = {"NBA": "2026-27", "NBA prev": "2025-26", "WNBA": "2026", "G League": "2025-26",
           "NCAA Men": "2026-27", "NCAA Women": "2026-27"}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def fix_mojibake(name: str) -> str:
    """'Luka DonÄiÄ' -> 'Luka Dončić' (UTF-8 read as Latin-1 by an earlier fetch)."""
    if not isinstance(name, str):
        return name
    try:
        fixed = name.encode("latin-1").decode("utf-8")
        return fixed
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


# ------------------------------------------------------------------ per source
def from_bref(df: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """Basketball-Reference totals (data-stat column names), NBA or WNBA."""
    name = "name_display" if "name_display" in df else "player"
    team = "team_name_abbr" if "team_name_abbr" in df else "team"
    games = "games" if "games" in df else "g"
    out = pd.DataFrame({
        "player": df[name].map(fix_mojibake), "team": df[team], "pos": df.get("pos"),
        "pid": df.get("player_href"), "g": _num(df[games]), "mp": _num(df["mp"]),
        "fgm": _num(df["fg"]), "fga": _num(df["fga"]), "fg3m": _num(df["fg3"]), "fg3a": _num(df["fg3a"]),
        "ftm": _num(df["ft"]), "fta": _num(df["fta"]), "orb": _num(df["orb"]),
        "trb": _num(df["trb"]), "ast": _num(df["ast"]), "stl": _num(df["stl"]), "blk": _num(df["blk"]),
        "tov": _num(df["tov"]), "pf": _num(df["pf"]), "pts": _num(df["pts"]),
    })
    out["drb"] = out["trb"] - out["orb"]
    # Traded players: one row per team plus a combined "2TM"/"3TM" row. Keep the combined
    # row (most games); key on the player id so two players with one name stay apart.
    key = out["pid"].fillna(out["player"])
    out = (out.assign(_k=key).sort_values("g", ascending=False)
              .drop_duplicates("_k").drop(columns="_k"))
    out["team"] = out["team"].replace({"2TM": "2 teams", "3TM": "3 teams", "4TM": "4 teams", "TOT": "2+ teams"})
    return _finish(out, league, season, "Basketball-Reference")


def from_espn(df: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """ESPN byathlete leaders (season totals in labeled columns)."""
    out = pd.DataFrame({
        "player": df["player"], "team": df["team"], "pos": df["position"], "pid": "espn:" + df["espn_id"].astype(str),
        "g": _num(df["general.gamesPlayed"]), "mp": _num(df["general.minutes"]),
        "fgm": _num(df["offensive.fieldGoalsMade"]), "fga": _num(df["offensive.fieldGoalsAttempted"]),
        "fg3m": _num(df["offensive.threePointFieldGoalsMade"]),
        "fg3a": _num(df["offensive.threePointFieldGoalsAttempted"]),
        "ftm": _num(df["offensive.freeThrowsMade"]), "fta": _num(df["offensive.freeThrowsAttempted"]),
        "trb": _num(df["general.rebounds"]), "ast": _num(df["offensive.assists"]),
        "stl": _num(df["defensive.steals"]), "blk": _num(df["defensive.blocks"]),
        "tov": _num(df["offensive.turnovers"]), "pf": _num(df["general.fouls"]), "pts": _num(df["offensive.points"]),
    })
    return _finish(out, league, season, "ESPN")


def from_nba_stats(df: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """stats.nba.com-style LeagueDashPlayerStats totals (used for the G League)."""
    out = pd.DataFrame({
        "player": df["PLAYER_NAME"], "team": df["TEAM_ABBREVIATION"], "pos": None,
        "pid": "gl:" + df["PLAYER_ID"].astype(str),
        "g": _num(df["GP"]), "mp": _num(df["MIN"]), "fgm": _num(df["FGM"]), "fga": _num(df["FGA"]),
        "fg3m": _num(df["FG3M"]), "fg3a": _num(df["FG3A"]), "ftm": _num(df["FTM"]), "fta": _num(df["FTA"]),
        "orb": _num(df["OREB"]), "drb": _num(df["DREB"]), "trb": _num(df["REB"]), "ast": _num(df["AST"]),
        "stl": _num(df["STL"]), "blk": _num(df["BLK"]), "tov": _num(df["TOV"]), "pf": _num(df["PF"]),
        "pts": _num(df["PTS"]),
    })
    return _finish(out, league, season, "NBA G League stats")


def _finish(out: pd.DataFrame, league: str, season: str, source: str) -> pd.DataFrame:
    out = out.copy()
    out["league"], out["season"], out["source"] = league, season, source
    out[COUNTS] = out[COUNTS].fillna(0.0)
    out = out[out["player"].notna() & (out["mp"] > 0)]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ everything
def load_all(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Every league from a ``data/raw/<season>`` folder written by scripts/fetch_data.py."""
    d = Path(raw_dir)
    r = lambda f: pd.read_csv(d / f, low_memory=False)
    out = {
        "NBA": from_bref(r("nba_totals.csv"), "NBA", SEASONS["NBA"]),
        "NBA prev": from_bref(r("nba_prev_totals.csv"), "NBA", SEASONS["NBA prev"]),
        "WNBA": from_bref(r("wnba_totals.csv"), "WNBA", SEASONS["WNBA"]),
        "G League": from_nba_stats(r("gleague_prev_totals.csv"), "G League", SEASONS["G League"]),
        "NCAA Men": from_espn(r("ncaam_espn.csv"), "NCAA Men", SEASONS["NCAA Men"]),
        "NCAA Women": from_espn(r("ncaaw_espn.csv"), "NCAA Women", SEASONS["NCAA Women"]),
    }
    return out


def manifest(raw_dir: str | Path) -> dict:
    return json.loads((Path(raw_dir) / "manifest.json").read_text())


def cross_check(bref: pd.DataFrame, espn: pd.DataFrame) -> pd.DataFrame:
    """Two independent sources for the same league should agree. Joins on name and
    compares season points, minutes and games for players in both."""
    norm = lambda s: s.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii") \
        .str.lower().str.replace(r"[^a-z ]", "", regex=True).str.replace(r"\s+(jr|sr|ii|iii|iv)$", "", regex=True)
    a = bref.assign(k=norm(bref["player"]))
    b = espn.assign(k=norm(espn["player"]))
    m = a.merge(b, on="k", suffixes=("_bref", "_espn"))
    return pd.DataFrame({
        "player": m["player_bref"],
        "pts_bref": m["pts_bref"], "pts_espn": m["pts_espn"],
        "mp_bref": m["mp_bref"], "mp_espn": m["mp_espn"],
        "g_bref": m["g_bref"], "g_espn": m["g_espn"],
    })
