"""Write and execute notebooks/next_man_up_2026_27.ipynb (narrative + live outputs)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# Next Man Up, 2026-27: player archetypes and style comps across the NBA, G League, WNBA and NCAA

**Question.** When a team loses a player (injury, trade, free agency), who plays most like him, on
another NBA roster, in the G League, or in college? And what kinds of players does the NBA actually have?

**Answer in one line.** Seven playing styles describe the league well enough to talk about, but styles are
a continuum, so the useful tool is a player-to-player similarity search that works across leagues.

*Data pulled 2026-11-28. The NBA and NCAA seasons are about 20 and 6 games old, so treat this-season
numbers as early reads. `scripts/fetch_data.py` refreshes them.*

### What changed from the 2024 version
| 2024 | 2026-27 |
|---|---|
| Per-game averages (mostly measure minutes) | Per-36 rates, shot profile, efficiency |
| Raw 3P%/FT% | Percentages shrunk toward league average (empirical Bayes) |
| MinMax-scaled across leagues | Standardized *within* each league |
| k = 5 chosen by position count | k chosen with BIC, silhouette, bootstrap stability |
| t-SNE picture, clusters fit separately | UMAP fit on the NBA, every league projected onto the same map |
| `k_closest_players` was a stub | Working cross-league similarity search, with "Match %" |
| NBA, WNBA, G League | + NCAA men's and women's |
"""),
code("""import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Image, display
from next_man_up import data, features as F, model as M, pipeline as P
pd.set_option("display.max_colwidth", 100); pd.set_option("display.width", 200)
RAW = ROOT / "data/raw/2026-27"
res = P.run(RAW)
print(f"{len(res.players):,} qualified players")"""),
md("""## 1. Data

| League | Season | Source |
|---|---|---|
| NBA | 2026-27 to date (+ 2025-26 for archetype fitting and role changes) | Basketball-Reference |
| WNBA | 2026 (complete) | Basketball-Reference |
| G League | 2025-26 (2026-27 regular season hadn't started) | NBA G League stats API |
| NCAA men's and women's | 2026-27 to date | ESPN |

Every file has a provenance record in `data/raw/2026-27/manifest.json` (URL, rows, time, errors).
stats.nba.com timed out from GitHub's servers and barttorvik.com refused scripted requests; both were
tried and logged."""),
code("""m = data.manifest(RAW)
pd.DataFrame([{"dataset": k, "rows": v.get("rows"), "source": v.get("source")}
              for k, v in m["datasets"].items() if v.get("ok")])"""),
md("""**Sample filters.** To be clustered a player needs a real sample: NBA 200+ minutes and 8+ games,
WNBA and G League 250+ and 10+, NCAA 120+ and 5+. The college filter also removes non-Division I
opponents who show up in ESPN's feed after one game against a D-I team."""),
code("""res.players.groupby(["league", "season"]).size().rename("qualified players").to_frame()"""),
md("""**Data check: two independent sources should agree.** Basketball-Reference and ESPN NBA totals,
joined on name:"""),
code("""espn = data.from_espn(pd.read_csv(RAW / "nba_espn.csv", low_memory=False), "NBA", "2026-27")
cc = data.cross_check(res.raw["NBA"], espn)
print(f"{len(cc)} players in both. Points identical: {(cc.pts_bref == cc.pts_espn).mean():.1%}. "
      f"Games identical: {(cc.g_bref == cc.g_espn).mean():.1%}. "
      f"Minutes within 1: {((cc.mp_bref - cc.mp_espn).abs() <= 1).mean():.1%}")"""),
md("""## 2. Features: how a player plays, not how much

Twelve features from the box score every source shares (ESPN's college feed has no offensive/defensive
rebound split, so rebounds are totals):

* **Per-36 rates:** shot attempts (a usage proxy), assists, turnovers, rebounds, steals, blocks, fouls
  (log-transformed; fouls weighted 0.5 because they're noisy).
* **Shot profile:** 3-point rate (3PA/FGA), free-throw rate (FTA/FGA).
* **Efficiency:** true shooting, 3P%, FT%, each shrunk toward the league average with a prior worth
  100, 60 and 40 attempts. 3P% on 15 attempts says almost nothing; shrinkage makes it say "about average".
* **Standardized within each league,** so a z-score reads "relative to his league". That's what lets a
  college center and an NBA center be compared at all."""),
code("""nba = res.players[res.players.league == "NBA"]
nba[["player", "team", *F.FEATURES]].sort_values("blk36", ascending=False).head(5).round(3)"""),
md("""## 3. How many archetypes?

Fit on 751 NBA player-seasons (this season's qualified players plus last season's full sample: twenty
games alone gave unstable clusters). Three criteria:"""),
code("""display(res.k_evidence.round(3))
Image(str(ROOT / "figures/k_selection.png"))"""),
md("""**Reading it honestly.** Silhouette is low at every k (0.11-0.17): NBA players don't form separate
islands, they spread along a continuum, which is also why the 2024 notebook's silhouette pointed at k = 2.
The Gaussian mixture BIC is lowest at **k = 7** (6-9 are close), and bootstrap stability there is ~0.6
(two resamples agree on about 60% of assignments, beyond chance).

So: seven archetypes as a shared vocabulary, a **fit** score for how squarely each player sits in his
group (about 30% of NBA players are hybrids), and the similarity search (section 6) for actual decisions."""),
md("""## 4. The seven archetypes

Each name is a direction in feature space, matched to the cluster centers with the Hungarian algorithm,
so the labels are reproducible when the data refreshes."""),
code("""Image(str(ROOT / "figures/archetype_profiles.png"))"""),
code("""ex = (nba[nba.fit >= 0.3].sort_values("mp", ascending=False).groupby("archetype")["player"]
        .apply(lambda s: ", ".join(s.head(5))))
pd.DataFrame({"what it means": pd.Series(M.BLURB), "NBA players squarely in it (most minutes)": ex,
              "NBA players": nba.archetype.value_counts()}).reindex(list(M.TEMPLATES))"""),
md("""**Sanity check against listed positions** (the model never saw positions): Rim Protectors are
centers, Volume Playmakers and Shot Creators are guards, and the wing/forward groups mix SG through PF,
which is the point: style cuts across the old position labels."""),
code("""P.position_check(res)"""),
md("""## 5. One map for every league

UMAP is fit on NBA players and every other league is projected onto the same coordinates (t-SNE, used in
2024, can't place new points). Same region, same style."""),
code("""Image(str(ROOT / "figures/next_man_up_map.png"), width=1000)"""),
code("""display(P.league_mix(res))
Image(str(ROOT / "figures/archetype_mix_by_league.png"))"""),
md("""Every league uses all seven styles in similar proportions. Because features are standardized within
each league, this says each league has the same *spread* of roles, not that a college Shot Creator is
NBA-ready."""),
md("""## 6. Next Man Up: the similarity search

`index.next_man_up(player, pool=[leagues], exclude_team=..., max_minutes_share=...)` returns the closest
players by style. **Match %** is calibrated on realistic comps: for every NBA player we take the
distances to his 25 closest NBA players. 50% = as close as a typical top-25 comp, 90% = closer than 90%
of them, 100% = closer than any. Cross-league matches run lower than NBA-to-NBA ones, as they should:
they compare players across different games.

### Use 1: injury or trade contingency
Under-used NBA players on other teams (at most 70% of his minutes) and G League options:"""),
code("""ix = res.index
for name in ["Jarrett Allen", "Stephen Curry", "Dyson Daniels"]:
    print(f"\\n{name}")
    display(ix.next_man_up(name, league="NBA", k=4, exclude_team=True, max_minutes_share=0.7))
    display(ix.next_man_up(name, league="NBA", pool=["G League"], k=3))"""),
md("""Allen-style rim protectors are easy to replace: the rookie Khaman Maluach is a 92% match on fewer
minutes. Curry is not: no under-used NBA player comes close, and even Jamal Murray, a starter, is about a
50% match. That leads to a league-wide question:

### Use 2: who is irreplaceable?
For every NBA regular (28+ minutes), his single closest match on another team:"""),
code("""rp = P.replaceability(res)
display(rp.head(10))
print(f"Median best match among {len(rp)} regulars: {rp.match.median():.0f}%")"""),
md("""Most regulars have a near-copy on another roster (the median best match is about 97%). The
exceptions are the players a front office can't plan around: Gobert, Giannis, Wembanyama and Dyson
Daniels have no one above 10%.

### Use 3: scouting college players
The most productive NCAA players so far (Hollinger Game Score per 36, 24+ minutes a game) with their
closest NBA comps. Early-season samples (5-7 games) and style, not draft value:"""),
code("""P.prospects(res, "NCAA Men", 15)"""),
code("""P.prospects(res, "NCAA Women", 12)"""),
md("""### Use 4: G League call-ups"""),
code("""P.prospects(res, "G League", 10, min_mpg=20)"""),
md("""## 7. Who changed roles since last season

NBA players squarely in a different archetype than in 2025-26 (fit >= 0.25 in both seasons). Moves
between Shot Creator and Volume Playmaker are driven by efficiency, so twenty games of shooting luck can
cause them; shot-profile moves (e.g. into or out of Spot-up Shooter) are more telling."""),
code("""rc = P.role_changes(res)
print(len(rc), "players")
rc[["player", "team", "moved", "fga36_prev", "fga36", "three_rate_prev", "three_rate"]].round(2)"""),
md("""## 8. Limitations and next steps

* **Box scores only.** No tracking or play-type data, so a cutter and a spot-up shooter with similar
  box scores look alike, and defense beyond steals and blocks is invisible.
* **Early season.** ~20 NBA and ~6 college games. Rates settle faster than percentages; percentages are
  shrunk to compensate. Re-run as the season goes on (`fetch-data` runs weekly).
* **Cross-league comps are style comps.** Standardizing within leagues removes level differences on
  purpose; a 95% match between a college guard and an NBA star is about role, not ability. A translation
  model (college → NBA rates) would be the next step for projection.
* **Continuum, not clusters.** Archetype labels are for communication; decisions should use the
  similarity scores and the fit score.
* **Next:** height/age/class for prospects, play-type data, and a stability check as the season grows."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = ROOT / "notebooks/next_man_up_2026_27.ipynb"
out.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out.parent)}})
nbf.write(nb, out)
print("wrote", out)
