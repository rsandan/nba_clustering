"""Rebuild every output from the raw data: tables, figures, the explorer page.

    python scripts/build.py --raw data/raw/2026-27
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from next_man_up import data, features as F, model as M, pipeline as P, viz  # noqa: E402


def fig_k(ev: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ev.k, ev.silhouette, "o-", color="#2563eb")
    ax[0].set_title("Silhouette (higher = more separated)")
    ax[1].plot(ev.k, ev.gmm_bic, "o-", color="#dc2626")
    ax[1].set_title("Gaussian mixture BIC (lower = better)")
    ax[2].errorbar(ev.k, ev.bootstrap_ari, yerr=ev.bootstrap_ari_sd, fmt="o-", color="#16a34a", capsize=3)
    ax[2].set_title("Bootstrap stability (ARI)")
    for a in ax:
        a.axvline(M.K, color="#9ca3af", ls="--", lw=1)
        a.set_xlabel("k")
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Choosing k on 751 NBA player-seasons (dashed: k = {M.K})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_profiles(cent: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    c = cent.reindex(list(M.TEMPLATES))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(c.columns)), [F.LABELS[f] for f in c.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(c.index)), c.index)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ax.text(j, i, f"{c.values[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.values[i, j]) > 1.1 else "black")
    fig.colorbar(im, ax=ax, label="z-score vs. league")
    ax.set_title("What defines each archetype (cluster centers, standard deviations from the NBA average)",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_mix(mix: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    left = np.zeros(len(mix))
    for a in mix.columns:
        ax.barh(mix.index, mix[a], left=left, color=M.COLORS[a], label=a)
        for y, (l, v) in enumerate(zip(left, mix[a])):
            if v >= 7:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5)
        left += mix[a].values
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of qualified players")
    ax.legend(ncol=4, bbox_to_anchor=(0, 1.02, 1, .2), loc="lower left", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw/2026-27"))
    args = ap.parse_args()
    out, figs, docs = ROOT / "outputs", ROOT / "figures", ROOT / "docs"
    for d in (out, figs, docs, ROOT / "data/processed"):
        d.mkdir(parents=True, exist_ok=True)

    res = P.run(args.raw)
    pl = res.players
    keep = ["player", "team", "pos", "league", "season", "source", "g", "mp", "mpg", "ppg", "rpg", "apg",
            *F.FEATURES, "archetype", "runner_up", "fit", "hybrid", "x", "y"]
    pl[keep].round(4).to_csv(ROOT / "data/processed/players_2026_27.csv", index=False)
    res.k_evidence.round(4).to_csv(out / "k_selection.csv", index=False)
    cent = res.arche.centroids.round(3)
    cent.to_csv(out / "archetype_centroids.csv")
    mix = P.league_mix(res)
    mix.to_csv(out / "archetype_mix_by_league.csv")
    P.position_check(res).to_csv(out / "archetype_vs_position_nba.csv")
    P.role_changes(res).round(3).to_csv(out / "nba_role_changes_2025_26_to_2026_27.csv", index=False)
    P.prospects(res, "NCAA Men", 25).to_csv(out / "ncaa_men_top25_nba_comps.csv", index=False)
    P.prospects(res, "NCAA Women", 25).to_csv(out / "ncaa_women_top25_wnba_comps.csv", index=False)
    P.prospects(res, "G League", 15, min_mpg=20).to_csv(out / "gleague_top15_nba_comps.csv", index=False)
    espn = data.from_espn(pd.read_csv(Path(args.raw) / "nba_espn.csv", low_memory=False), "NBA", "2026-27")
    cc = data.cross_check(res.raw["NBA"], espn)
    pd.DataFrame([{"players_matched": len(cc), "points_exact_match_pct": round((cc.pts_bref == cc.pts_espn).mean() * 100, 2),
                   "games_exact_match_pct": round((cc.g_bref == cc.g_espn).mean() * 100, 2),
                   "minutes_within_1_pct": round(((cc.mp_bref - cc.mp_espn).abs() <= 1).mean() * 100, 2)}]
                 ).to_csv(out / "source_cross_check_nba.csv", index=False)

    fig_k(res.k_evidence, figs / "k_selection.png")
    fig_profiles(cent, figs / "archetype_profiles.png")
    fig_mix(mix, figs / "archetype_mix_by_league.png")
    viz.preview_png(pl, figs / "next_man_up_map.png")
    shutil.copy(figs / "next_man_up_map.png", ROOT / "clustering_preview.png")
    m = data.manifest(args.raw)
    note = (f"Data pulled {m['fetched_at'][:10]}: NBA 2026-27 to date and 2025-26 (Basketball-Reference), "
            "WNBA 2026 (Basketball-Reference), G League 2025-26 (NBA G League stats), NCAA 2026-27 to date (ESPN)")
    viz.explorer_html(pl, res.Z, res.index, docs / "index.html", note)
    print(f"{len(pl)} players; archetypes: {res.arche.names}")
    print(mix.to_string())


if __name__ == "__main__":
    main()
