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
    """A stats table from a Basketball-Reference page (tables hidden in HTML comments included).
    Sports-Reference asks for <= 20 requests a minute, so we wait 4s between calls."""
    wait = 4.0 - (time.time() - _last_bref[0])
    if wait > 0:
        time.sleep(wait)
    r = S.get(url, timeout=40)
    _last_bref[0] = time.time()
    r.raise_for_status()
    html = r.text.replace("<!--", "").replace("-->", "")
    tables = pd.read_html(io.StringIO(html), attrs={"id": table_id} if table_id else None)
    df = max(tables, key=len)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[-1] for c in df.columns]
    # header rows repeat inside the table body every 20 players
    first = df.columns[0]
    df = df[df[first].astype(str) != first]
    if "Player" in df:
        df = df[df["Player"].astype(str) != "Player"]
        df = df[~df["Player"].astype(str).str.contains("League Average", na=False)]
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


# ------------------------------------------------------------------ the plan
B = "https://www.basketball-reference.com"
PLAN: dict[str, list[tuple[str, callable]]] = {
    # NBA 2026-27 (in progress)
    "nba_per_game": [(f"{B}/leagues/NBA_{NBA_YEAR}_per_game.html", lambda u: bref_table(u, "per_game_stats"))],
    "nba_per_poss": [(f"{B}/leagues/NBA_{NBA_YEAR}_per_poss.html", lambda u: bref_table(u, "per_poss_stats"))],
    "nba_advanced": [(f"{B}/leagues/NBA_{NBA_YEAR}_advanced.html", lambda u: bref_table(u, "advanced"))],
    "nba_api_base": [("stats.nba.com LeagueDashPlayerStats 00 Base", lambda u: nba_api_players("00", NBA_SEASON, "Base"))],
    "nba_api_adv": [("stats.nba.com LeagueDashPlayerStats 00 Advanced",
                     lambda u: nba_api_players("00", NBA_SEASON, "Advanced"))],
    # WNBA 2026 (complete)
    "wnba_per_game": [(f"{B}/wnba/years/{WNBA_YEAR}_per_game.html", lambda u: bref_table(u, "per_game"))],
    "wnba_advanced": [(f"{B}/wnba/years/{WNBA_YEAR}_advanced.html", lambda u: bref_table(u, "advanced"))],
    "wnba_totals": [(f"{B}/wnba/years/{WNBA_YEAR}_totals.html", lambda u: bref_table(u, "totals"))],
    "wnba_api_base": [("stats.nba.com LeagueDashPlayerStats 10 Base",
                       lambda u: nba_api_players("10", str(WNBA_YEAR), "Base"))],
    "wnba_api_adv": [("stats.nba.com LeagueDashPlayerStats 10 Advanced",
                      lambda u: nba_api_players("10", str(WNBA_YEAR), "Advanced"))],
    # G League 2026-27 (just started) and 2025-26 (complete), in case the new season is too young
    "gleague_api_base": [("stats.nba.com LeagueDashPlayerStats 20 Base 2026-27",
                          lambda u: nba_api_players("20", NBA_SEASON, "Base"))],
    "gleague_api_adv": [("stats.nba.com LeagueDashPlayerStats 20 Advanced 2026-27",
                         lambda u: nba_api_players("20", NBA_SEASON, "Advanced"))],
    "gleague_prev_api_base": [("stats.nba.com LeagueDashPlayerStats 20 Base 2025-26",
                               lambda u: nba_api_players("20", "2025-26", "Base"))],
    "gleague_bref_per_game": [(f"{B}/gleague/years/{NBA_YEAR}_per_game.html", lambda u: bref_table(u)),
                              (f"{B}/gleague/years/{NBA_YEAR - 1}_per_game.html", lambda u: bref_table(u))],
    "gleague_espn": [("espn nba-development 2027", lambda u: espn_byathlete("nba-development", NBA_YEAR))],
    # NCAA 2026-27 (in progress)
    "ncaam_torvik": [("barttorvik getadvstats 2027", lambda u: torvik(NBA_YEAR))],
    "ncaam_espn": [("espn mens-college-basketball 2027", lambda u: espn_byathlete("mens-college-basketball", NBA_YEAR))],
    "ncaaw_espn": [("espn womens-college-basketball 2027",
                    lambda u: espn_byathlete("womens-college-basketball", NBA_YEAR))],
    # ESPN fallbacks for the pro leagues
    "nba_espn": [("espn nba 2027", lambda u: espn_byathlete("nba", NBA_YEAR))],
    "wnba_espn": [("espn wnba 2026", lambda u: espn_byathlete("wnba", WNBA_YEAR))],
}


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
