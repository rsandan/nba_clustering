"""Fetch one season of player stats for every league in the study.

Runs in GitHub Actions (the sports sites aren't reachable from everywhere). Every
dataset has several sources tried in order; whatever works is written to
``data/raw/<season>/`` with a ``manifest.json`` recording the URL, row count,
columns, time and any error, so every number in the analysis traces to a source.

    python scripts/fetch_data.py --out data/raw/2026-27
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
S = requests.Session()
S.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})

NBA_YEAR = 2027          # Basketball-Reference names seasons by the year they end (2026-27)
WNBA_YEAR = 2026         # the most recent completed WNBA season
NBA_SEASON = "2026-27"


# ------------------------------------------------------------------ Basketball-Reference
_last_bref = [0.0]


def bref_table(url: str, table_id: str | None = None) -> pd.DataFrame:
    """A stats table from a Basketball-Reference page, read cell by cell from each cell's
    ``data-stat`` attribute (pandas.read_html merges cells on some WNBA pages). Tables
    hidden in HTML comments are included. Sports-Reference asks for <= 20 requests a
    minute, so we wait 4 s between calls."""
    from bs4 import BeautifulSoup
    wait = 4.0 - (time.time() - _last_bref[0])
    if wait > 0:
        time.sleep(wait)
    r = S.get(url, timeout=40)
    _last_bref[0] = time.time()
    r.raise_for_status()
    html = r.content.decode("utf-8", errors="replace")      # the server omits the charset
    soup = BeautifulSoup(html.replace("<!--", "").replace("-->", ""), "lxml")
    tables = [soup.find("table", id=table_id)] if table_id else soup.find_all("table")
    tables = [t for t in tables if t is not None]
    if not tables:
        raise RuntimeError(f"no table {table_id!r}")
    best = []
    for t in tables:
        rows = []
        for tr in t.select("tbody tr"):
            if "thead" in (tr.get("class") or []):
                continue                       # repeated header rows
            cells = tr.find_all(["th", "td"])
            row = {}
            for c in cells:
                key = c.get("data-stat")
                if not key or key in row:       # first cell wins (some WNBA rows nest cells)
                    continue
                a = c.find("a")
                if key in ("player", "name_display") and a is not None:
                    row[key] = a.get_text(strip=True)          # the link text is just the name
                    row["player_href"] = a.get("href")
                else:
                    row[key] = c.find(string=True, recursive=False) or c.get_text(strip=True)
                    row[key] = str(row[key]).strip()
            if row:
                rows.append(row)
        if len(rows) > len(best):
            best = rows
    df = pd.DataFrame(best)
    name_col = "player" if "player" in df else "name_display" if "name_display" in df else None
    if name_col:
        df = df[df[name_col].astype(str).str.len() > 0]
        df = df[~df[name_col].astype(str).str.contains("League Average", na=False)]
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ stats.nba.com (nba_api)
def nba_api_players(league_id: str, season: str, measure: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguedashplayerstats
    res = leaguedashplayerstats.LeagueDashPlayerStats(
        league_id_nullable=league_id, season=season, per_mode_detailed="Totals",
        measure_type_detailed_defense=measure, season_type_all_star="Regular Season", timeout=60)
    return res.get_data_frames()[0]


# ------------------------------------------------------------------ ESPN
def espn_byathlete(sport: str, season: int, page_size: int = 200, max_pages: int = 60) -> pd.DataFrame:
    """Every player's season stats from ESPN's leaders endpoint, labeled columns."""
    base = (f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/{sport}/statistics/byathlete")
    rows, page, pages = [], 1, 1
    labels: dict[str, list[str]] = {}
    while page <= min(pages, max_pages):
        r = S.get(base, params={"region": "us", "lang": "en", "contentorigin": "espn", "isqualified": "false",
                                "page": page, "limit": page_size, "season": season, "seasontype": 2,
                                "sort": "general.avgMinutes:desc"}, timeout=40)
        r.raise_for_status()
        js = r.json()
        for cat in js.get("categories", []):
            labels[cat["name"]] = cat.get("names") or cat.get("labels") or []
        for a in js.get("athletes", []):
            ath = a.get("athlete", {})
            row = {"espn_id": ath.get("id"), "player": ath.get("displayName"),
                   "team": ath.get("teamShortName") or ath.get("teamName"),
                   "position": (ath.get("position") or {}).get("abbreviation")}
            for cat in a.get("categories", []):
                names = labels.get(cat.get("name"), [])
                vals = cat.get("totals") or cat.get("values") or []
                for n, v in zip(names, vals):
                    row[f"{cat.get('name')}.{n}"] = v
            rows.append(row)
        pages = int(js.get("pagination", {}).get("pages", 1) or 1)
        page += 1
        time.sleep(0.6)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Bart Torvik (college)
def torvik(year: int) -> pd.DataFrame:
    r = S.get("https://barttorvik.com/getadvstats.php", params={"year": year, "csv": 1}, timeout=60)
    r.raise_for_status()
    text = r.text
    if text.lstrip().startswith("<") or text.count("\n") < 100:
        raise RuntimeError(f"not a CSV (first bytes: {text[:80]!r})")
    return pd.read_csv(io.StringIO(text), header=None, low_memory=False)


# ------------------------------------------------------------------ G League stats API
def gleague_api(season: str) -> pd.DataFrame:
    """stats.gleague.nba.com: same API as stats.nba.com, different host (which does answer)."""
    url = "https://stats.gleague.nba.com/stats/leaguedashplayerstats"
    params = {"LeagueID": "20", "Season": season, "SeasonType": "Regular Season", "PerMode": "Totals",
              "MeasureType": "Base", "PaceAdjust": "N", "PlusMinus": "N", "Rank": "N", "Month": 0,
              "OpponentTeamID": 0, "Period": 0, "LastNGames": 0, "TeamID": 0}
    headers = {"Origin": "https://gleague.nba.com", "Referer": "https://gleague.nba.com/",
               "Accept": "application/json, text/plain, */*", "x-nba-stats-origin": "stats",
               "x-nba-stats-token": "true"}
    r = S.get(url, params=params, headers=headers, timeout=45)
    r.raise_for_status()
    rs = r.json()["resultSets"][0]
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def bref_probe(url: str) -> pd.DataFrame:
    """Which tables a Basketball-Reference page has (ids, row counts, first columns)."""
    from bs4 import BeautifulSoup
    time.sleep(4)
    r = S.get(url, timeout=40)
    r.raise_for_status()
    soup = BeautifulSoup(r.text.replace("<!--", "").replace("-->", ""), "lxml")
    out = []
    for t in soup.find_all("table"):
        stats = [c.get("data-stat") for c in (t.select_one("tbody tr") or t).find_all(["th", "td"])][:12]
        links = [a.get("href") for a in t.select("tbody a")][:3]
        out.append({"id": t.get("id"), "rows": len(t.select("tbody tr")), "stats": "|".join(map(str, stats)),
                    "links": "|".join(map(str, links))})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ RealGM (G League)
def realgm(league: str, year: int, stat: str = "Totals") -> pd.DataFrame:
    """All players (not just qualified), every page of RealGM's league stats table."""
    frames = []
    for page in range(1, 12):
        url = (f"https://basketball.realgm.com/{league}/stats/{year}/{stat}/All/points/All/desc/{page}/"
               "Regular_Season")
        r = S.get(url, timeout=40)
        r.raise_for_status()
        try:
            tables = pd.read_html(io.StringIO(r.text))
        except ValueError:
            break
        df = max(tables, key=len)
        if df.empty or (frames and df.iloc[0].tolist() == frames[-1].iloc[0].tolist()):
            break
        frames.append(df)
        if len(df) < 100:
            break
        time.sleep(2.5)
    if not frames:
        raise RuntimeError("no tables")
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ the plan
B = "https://www.basketball-reference.com"
PLAN: dict[str, list[tuple[str, callable]]] = {
    # NBA 2026-27 (in progress) + 2025-26 for year-over-year role changes
    "nba_totals": [(f"{B}/leagues/NBA_{NBA_YEAR}_totals.html", lambda u: bref_table(u, "totals_stats"))],
    "nba_per_game": [(f"{B}/leagues/NBA_{NBA_YEAR}_per_game.html", lambda u: bref_table(u, "per_game_stats"))],
    "nba_advanced": [(f"{B}/leagues/NBA_{NBA_YEAR}_advanced.html", lambda u: bref_table(u, "advanced"))],
    "nba_prev_totals": [(f"{B}/leagues/NBA_{NBA_YEAR - 1}_totals.html", lambda u: bref_table(u, "totals_stats"))],
    # WNBA 2026 (complete)
    "wnba_totals": [(f"{B}/wnba/years/{WNBA_YEAR}_totals.html", lambda u: bref_table(u, "totals"))],
    "wnba_advanced": [(f"{B}/wnba/years/{WNBA_YEAR}_advanced.html", lambda u: bref_table(u, "advanced"))],
    # G League: 2026-27 has barely started, so 2025-26 (complete) too
    "gleague_totals": [("stats.gleague.nba.com 2026-27", lambda u: gleague_api(NBA_SEASON))],
    "gleague_prev_totals": [("stats.gleague.nba.com 2025-26", lambda u: gleague_api("2025-26")),
                            (f"{B}/gleague/years/{NBA_YEAR - 1}_totals.html", lambda u: bref_table(u))],
    "probe_gleague_season": [(f"{B}/gleague/years/{NBA_YEAR - 1}.html", bref_probe)],
    "probe_gleague_index": [(f"{B}/gleague/", bref_probe)],
    # NCAA 2026-27 (in progress)
    "ncaam_espn": [("espn mens-college-basketball 2027", lambda u: espn_byathlete("mens-college-basketball", NBA_YEAR))],
    "ncaaw_espn": [("espn womens-college-basketball 2027",
                    lambda u: espn_byathlete("womens-college-basketball", NBA_YEAR))],
    # Independent second source for the pro leagues, used to cross-check Basketball-Reference
    "nba_espn": [("espn nba 2027", lambda u: espn_byathlete("nba", NBA_YEAR))],
    "wnba_espn": [("espn wnba 2026", lambda u: espn_byathlete("wnba", WNBA_YEAR))],
}
# Not used: stats.nba.com (nba_api) times out from GitHub's runners, and barttorvik.com
# returns 403 to scripts. Both were tried on 2026-11-28; see the first manifest in git history.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/2026-27")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "datasets": {}}
    for name, attempts in PLAN.items():
        if args.only and name not in args.only:
            continue
        entry = {"attempts": []}
        for url, fn in attempts:
            t0 = time.time()
            try:
                df = fn(url)
                if df is None or df.empty:
                    raise RuntimeError("empty table")
                df.to_csv(out / f"{name}.csv", index=False)
                entry.update(ok=True, source=url, rows=len(df), columns=[str(c) for c in df.columns][:80])
                entry["attempts"].append({"url": url, "ok": True, "seconds": round(time.time() - t0, 1)})
                print(f"OK   {name:24s} {len(df):6d} rows  {url}")
                break
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"[:300]
                entry["attempts"].append({"url": url, "ok": False, "error": msg,
                                          "seconds": round(time.time() - t0, 1)})
                print(f"FAIL {name:24s} {msg}  {url}")
                if "--debug" in sys.argv:
                    traceback.print_exc()
        entry.setdefault("ok", False)
        manifest["datasets"][name] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
