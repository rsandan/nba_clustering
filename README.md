# Next Man Up: Player Archetypes and Style Comps Across the NBA, G League, WNBA and NCAA

![Next Man Up map](./clustering_preview.png)

**[Explore the interactive map →](https://rsandan.github.io/next-man-up/)** Search any of 5,209 players and see
their archetype and who plays most like them.

When a team loses a player to injury, a trade or free agency, the question is the same: *who plays most
like him?* This project answers it with box-score data for **2026-27**, across five leagues, by:

1. learning **seven NBA playing styles** from how players play (not how much),
2. putting every league on **one shared map**, so a college center and an NBA center can be compared, and
3. a **similarity search** ("Next Man Up") that finds the closest players to anyone, in any league.

*Data pulled Nov 28, 2026 (about 20 NBA games and 6 college games into the season). A GitHub Action
refreshes it weekly.*

---

## Key findings

- **NBA styles are a continuum, not tidy groups.** Silhouette scores are low at every number of clusters
  (0.11-0.17), so archetypes are a shared vocabulary, and decisions should use player-to-player
  similarity. About 30% of NBA players are hybrids between two archetypes.
- **Seven archetypes fit best.** A Gaussian mixture's BIC is lowest at k = 7 on 751 NBA player-seasons,
  with moderate bootstrap stability (ARI ≈ 0.6).
- **A few players have no "next man up."** The typical NBA regular has a ~97% style match on another
  roster. Rudy Gobert (3%), Giannis Antetokounmpo (7%), Victor Wembanyama (8%) and Dyson Daniels (9%)
  have no one close. Rim protectors like Jarrett Allen are the easiest to replace (rookie Khaman Maluach
  is a 92% match on fewer minutes).
- **Every league has the same spread of roles.** All seven archetypes appear in every league at 9-21%.
- **G League call-ups:** Mac McClung's 2025-26 G League profile is a 90% match for Tyrese Maxey's
  NBA role; Drew Timme's is an 82% match for Jalen Johnson's.
- **35 NBA players changed roles since last season,** e.g. Lauri Markkanen and Michael Porter Jr. (Shot
  Creator → Stretch Big) and Isaiah Hartenstein (Rim Protector → Interior Hub).

## The seven archetypes

![Archetype profiles](./figures/archetype_profiles.png)

| Archetype | What it means | NBA examples (2026-27) |
|---|---|---|
| **Shot Creator** | High-usage guard or wing who scores efficiently at all three levels | Tyrese Maxey, Jalen Brunson, Donovan Mitchell, Stephen Curry |
| **Volume Playmaker** | Runs the offense with lots of assists and turnovers; efficiency still developing | Trae Young, Jeremiah Fears, Darius Acuff Jr. |
| **Interior Hub** | High-usage forward or big who creates, rebounds and gets to the line, mostly inside the arc | Nikola Jokić, Cooper Flagg, LeBron James, Giannis Antetokounmpo |
| **Spot-up Shooter** | Lives behind the arc, takes care of the ball, plays off others | Klay Thompson, Duncan Robinson, Desmond Bane |
| **Defensive Wing** | Low-usage perimeter defender who gets steals; the jumper comes and goes | Dyson Daniels, Luguentz Dort, Marcus Smart |
| **Stretch Big** | Frontcourt size stats with enough shooting to space the floor; low usage | Lauri Markkanen, P.J. Washington, Jabari Smith Jr. |
| **Rim Protector** | Protects the rim and rebounds; rarely shoots threes | Rudy Gobert, Jarrett Allen, Walker Kessler |

The model never sees positions, yet 28 of 31 Rim Protectors are listed centers and Volume Playmakers are
mostly point guards ([`outputs/archetype_vs_position_nba.csv`](outputs/archetype_vs_position_nba.csv)).

![Archetype mix by league](./figures/archetype_mix_by_league.png)

## Next Man Up in practice

```python
from next_man_up import pipeline
res = pipeline.run("data/raw/2026-27")

# Injury/trade contingency: under-used players on other teams + G League options
res.index.next_man_up("Jarrett Allen", league="NBA", exclude_team=True, max_minutes_share=0.7)
res.index.next_man_up("Jarrett Allen", league="NBA", pool=["G League"])

# Scouting: closest NBA comps for a college player
res.index.next_man_up("JuJu Watkins", league="NCAA Women", pool=["WNBA"], k=3)
```

**Match %** is calibrated on realistic comps: for every NBA player, the distances to his 25 closest NBA
players. 50% = as close as a typical top-25 comp; 100% = closer than any.

**Most productive college players so far** (Hollinger Game Score per 36) and their closest pro comps:

| Player | Team (ESPN) | PPG | Archetype | Closest NBA comps |
|---|---|---|---|---|
| Andrej Stojakovic | ILL | 23.5 | Interior Hub | Kevin Durant (72%), Shai Gilgeous-Alexander (60%), Jayson Tatum (46%) |
| Dior Johnson | UCF | 27.6 | Shot Creator | Stephen Curry (50%), Jamal Murray (32%), Tyrese Maxey (30%) |
| Quante Berry | LAM | 23.0 | Interior Hub | Caleb Wilson (59%), Donovan Mitchell (43%), Scottie Barnes (35%) |
| Jake Hall | UNM | 26.8 | Shot Creator | Kyrie Irving (39%), Saddiq Bey (35%), Nickeil Alexander-Walker (28%) |

| Player | Team (ESPN) | PPG | Archetype | Closest WNBA comps |
|---|---|---|---|---|
| JuJu Watkins | USC | 23.7 | Interior Hub | Aliyah Boston (51%), A'ja Wilson (38%), Breanna Stewart (12%) |
| Kennedy Blair | MSU | 18.4 | Interior Hub | Olivia Miles (66%), A'ja Wilson (22%), Sonia Citron (20%) |

Full top-25 lists: [`outputs/`](outputs/). Cross-league matches run lower than NBA-to-NBA matches, as they
should. A low match for a college star (Hannah Hidalgo's best WNBA comp is 5%) means her college role is
more extreme, relative to her league, than any WNBA player's role is relative to hers: common for
dominant college players.

## Method

| Step | Choice | Why |
|---|---|---|
| Features | 12 per-player style features: per-36 shots, assists, turnovers, rebounds, steals, blocks, fouls; 3-point rate; free-throw rate; true shooting; 3P%; FT% | Per-game averages mostly measure minutes; rates and shot profile measure style |
| Small samples | Percentages shrunk toward the league average (beta-binomial prior worth 100 / 60 / 40 attempts for TS / 3P / FT); minimum minutes and games per league | 3P% on 15 attempts is noise |
| Scaling | Log for skewed rates, then z-scores **within each league** | Makes "relative to his league" comparable across leagues |
| Archetypes | k-means on NBA 2026-27 + 2025-26 (751 player-seasons), k = 7 by BIC, silhouette and bootstrap stability; names matched to cluster centers by the Hungarian algorithm | Twenty games alone gave unstable clusters; names reproduce on refresh |
| Other leagues | Assigned to the nearest NBA archetype in within-league z-space | One vocabulary for five leagues |
| Map | UMAP fit on NBA players; other leagues projected with `transform` | t-SNE (used in 2024) can't place new points |
| Similarity | Euclidean distance in the weighted z-space; Match % from NBA top-25 neighbor distances | Interpretable scores for decisions |

![Choosing k](./figures/k_selection.png)

**Data quality checks.** Basketball-Reference and ESPN agree exactly on points and games for all 483 NBA
players in both sources ([`outputs/source_cross_check_nba.csv`](outputs/source_cross_check_nba.csv)).
Every raw file has a provenance record (URL, rows, time) in
[`data/raw/2026-27/manifest.json`](data/raw/2026-27/manifest.json).

| League | Season | Qualified players | Source |
|---|---|---|---|
| NBA | 2026-27 to date (+ 2025-26 for fitting) | 288 (+463) | Basketball-Reference |
| G League | 2025-26 (2026-27 regular season hadn't started) | 360 | NBA G League stats |
| WNBA | 2026 | 159 | Basketball-Reference |
| NCAA Men | 2026-27 to date | 2,228 | ESPN |
| NCAA Women | 2026-27 to date | 2,174 | ESPN |

## Limitations

- **Box scores only.** No tracking or play-type data: a cutter and a spot-up shooter can look alike, and
  defense beyond steals and blocks is invisible. College rebounds aren't split offensive/defensive.
- **Early season.** About 20 NBA and 6 college games. Rates settle quickly; percentages are shrunk to
  compensate. Moves between Shot Creator and Volume Playmaker are efficiency-driven and partly shooting
  luck at this sample size.
- **Style, not talent.** Within-league standardization removes level differences on purpose. Translating
  college or G League production to NBA level is the natural next model.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_data.py --out data/raw/2026-27   # or use the committed snapshot
python scripts/build.py                               # tables, figures, explorer (docs/index.html)
python scripts/make_notebook.py                       # re-executes the analysis notebook
pytest -q
```

## Project layout

```
notebooks/next_man_up_2026_27.ipynb   the analysis, executed, with narrative
next_man_up/                          data loading, features, archetypes, similarity, figures
scripts/fetch_data.py                 multi-source fetch with provenance (runs in GitHub Actions)
scripts/build.py                      every output from raw data
data/raw/2026-27/                     raw pulls + manifest.json
data/processed/players_2026_27.csv    every qualified player: features, archetype, fit, map position
outputs/                              result tables (comps, role changes, k selection, checks)
figures/                              charts used here and in the notebook
docs/index.html                       the interactive explorer
archive/2023-24/                      the original 2024 project, unchanged
tests/                                unit tests for parsing, features, naming and search
```

## Versions

- **2026-27 (this version):** rebuilt methodology, NCAA men's and women's added, similarity search,
  interactive explorer.
- **2023-24 (July 2024):** the original notebook, in [`archive/2023-24/`](archive/2023-24/) and on the
  [`archive-2023-24`](https://github.com/rsandan/nba_clustering/tree/archive-2023-24) branch.
