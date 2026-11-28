"""Figures: the portfolio preview (static) and the Next Man Up explorer (interactive)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .model import BLURB, COLORS, TEMPLATES

BG, INK, MUTED, GRID = "#0d1017", "#f3f4f6", "#9ca3af", "#1f2937"
PRO_FOR = {"NBA": "NBA", "G League": "NBA", "NCAA Men": "NBA", "WNBA": "WNBA", "NCAA Women": "WNBA"}


# Household names first, so the map reads at thumbnail size; any archetype without one
# falls back to its highest scorer who sits squarely in it.
FAMOUS = ["Nikola Jokić", "Luka Dončić", "Shai Gilgeous-Alexander", "Victor Wembanyama", "Stephen Curry",
          "Giannis Antetokounmpo", "Rudy Gobert", "Trae Young", "Cooper Flagg", "Jayson Tatum", "Tyrese Maxey",
          "Dyson Daniels", "Klay Thompson", "Jalen Brunson", "Anthony Edwards", "Lauri Markkanen",
          "Duncan Robinson", "Jarrett Allen", "Kevin Durant", "LeBron James", "Draymond Green", "Alex Caruso"]


def _exemplars(nba: pd.DataFrame, per: int = 2) -> pd.DataFrame:
    rows = []
    for a, g in nba.groupby("archetype"):
        named = g[g["player"].isin(FAMOUS)].assign(rank=lambda d: d["player"].map(FAMOUS.index)).sort_values("rank")
        rest = g[(g["fit"] >= 0.3) & ~g["player"].isin(named["player"])].sort_values("ppg", ascending=False)
        rows.append(pd.concat([named, rest]).head(per))
    return pd.concat(rows)


def _place_labels(ax, labels: pd.DataFrame, fig) -> None:
    """Label points without overlaps or running off the panel: try four positions, skip if none fit."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    placed = []
    offsets = [(7, 6, "left", "bottom"), (-7, 6, "right", "bottom"), (7, -6, "left", "top"), (-7, -6, "right", "top")]
    for r in labels.itertuples():
        for dx, dy, ha, va in offsets:
            t = ax.annotate(r.player, (r.x, r.y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=13, color=INK, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=.7))
            bb = t.get_window_extent(renderer).expanded(1.04, 1.1)
            inside = axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1
            if inside and not any(bb.overlaps(o) for o in placed):
                placed.append(bb)
                ax.scatter([r.x], [r.y], s=110, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=5)
                break
            t.remove()


def preview_png(players: pd.DataFrame, path: str | Path, season: str = "2026-27") -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager  # noqa: F401  (default font is fine)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    xlim = (players["x"].quantile(.005) - .6, players["x"].quantile(.995) + .6)
    ylim = (players["y"].quantile(.005) - .6, players["y"].quantile(.995) + .6)

    def panel(ax, df, title, sub, size, labels=None):
        ax.set_facecolor(BG)
        for a, c in COLORS.items():
            d = df[df["archetype"] == a]
            ax.scatter(d["x"], d["y"], s=size, c=c, alpha=.82, linewidths=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(title, loc="left", fontsize=20 if labels is not None else 17, fontweight="bold", color=INK, pad=8)
        ax.text(0, 1.005, "", transform=ax.transAxes)
        ax.text(1, 1.012, sub, transform=ax.transAxes, ha="right", va="bottom", fontsize=12.5, color=MUTED)
        if labels is not None:
            _place_labels(ax, labels, fig)

    nba = players[players["league"] == "NBA"]
    ax = fig.add_axes([0.035, 0.12, 0.555, 0.70])
    panel(ax, nba, "NBA", f"{season} · {len(nba)} players", 70, _exemplars(nba))
    spots = {"G League": [0.625, 0.49, 0.17, 0.33], "WNBA": [0.81, 0.49, 0.17, 0.33],
             "NCAA Men": [0.625, 0.12, 0.17, 0.33], "NCAA Women": [0.81, 0.12, 0.17, 0.33]}
    seasons = players.groupby("league")["season"].first()
    for lg, box in spots.items():
        d = players[players["league"] == lg]
        panel(fig.add_axes(box), d, lg, f"{seasons.get(lg, '')} · {len(d):,}", 6 if len(d) > 1000 else 14)

    fig.text(0.035, 0.935, "Next Man Up", fontsize=40, fontweight="bold", color=INK)
    fig.text(0.035, 0.885, "Seven NBA playing styles, learned from box scores and mapped onto the G League, "
             "WNBA and college basketball. Each dot is a player; nearby dots play alike.",
             fontsize=16, color=MUTED)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", ls="", markersize=12, markerfacecolor=COLORS[a], markeredgewidth=0,
                      label=a) for a in TEMPLATES]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.02), ncol=7, frameon=False,
               fontsize=15, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    fig.savefig(path, facecolor=BG, dpi=100)
    plt.close(fig)


def _comps(players: pd.DataFrame, Z: pd.DataFrame, index) -> dict[int, list]:
    """Top-5 same-league comps and top-3 pro comps for every player (row index -> lists)."""
    out = {i: {"same": [], "pro": []} for i in players.index}
    Zv = Z.values
    for lg, g in players.groupby("league"):
        for kind, pool_lg, k in (("same", lg, 5), ("pro", PRO_FOR[lg], 3)):
            if kind == "pro" and pool_lg == lg:
                continue
            pool = players.index[players["league"] == pool_lg].to_numpy()
            nn = NearestNeighbors(n_neighbors=min(k + 1, len(pool))).fit(Zv[pool])
            dist, idx = nn.kneighbors(Zv[g.index])
            for row, (ds, ids) in zip(g.index, zip(dist, idx)):
                picks = [(pool[j], d) for j, d in zip(ids, ds) if pool[j] != row][:k]
                out[row][kind] = [[int(j), float(index.match_pct(np.array([d]))[0])] for j, d in picks]
    return out


def explorer_html(players: pd.DataFrame, Z: pd.DataFrame, index, path: str | Path, season_note: str) -> None:
    """A single self-contained page: map + search + comps. Plotly.js from a CDN."""
    p = players.reset_index(drop=True)
    comps = _comps(p, Z.reset_index(drop=True), index)
    rows = []
    for i, r in p.iterrows():
        rows.append([r["player"], r["team"], r["league"], r["archetype"], round(float(r["x"]), 3),
                     round(float(r["y"]), 3), r["ppg"], r["rpg"], r["apg"], r["mpg"], int(r["g"]),
                     comps[i]["same"], comps[i]["pro"], r["runner_up"], bool(r["hybrid"])])
    payload = {"rows": rows, "colors": COLORS, "blurbs": BLURB, "order": list(TEMPLATES),
               "seasons": p.groupby("league")["season"].first().to_dict(), "note": season_note}
    html = (Path(__file__).with_name("explorer_template.html").read_text()
            .replace("/*DATA*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
    Path(path).write_text(html, encoding="utf-8")
