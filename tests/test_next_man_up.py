"""Unit tests for the pieces most likely to be silently wrong: parsing, feature math,
standardization, archetype naming and the similarity search."""
import numpy as np
import pandas as pd
import pytest

from next_man_up import data, features as F, model as M
from next_man_up.similarity import StyleIndex


def bref_rows():
    base = dict(pos="SG", fg=100, fga=200, fg3=40, fg3a=100, ft=50, fta=60, orb=10, trb=50, ast=40, stl=10,
                blk=5, tov=20, pf=30, pts=290, mp=600)
    return pd.DataFrame([
        {**base, "name_display": "Traded Guy", "team_name_abbr": "2TM", "games": 20, "player_href": "/p/t1"},
        {**base, "name_display": "Traded Guy", "team_name_abbr": "AAA", "games": 12, "player_href": "/p/t1", "mp": 300},
        {**base, "name_display": "Traded Guy", "team_name_abbr": "BBB", "games": 8, "player_href": "/p/t1", "mp": 300},
        {**base, "name_display": "Same Name", "team_name_abbr": "CCC", "games": 10, "player_href": "/p/s1"},
        {**base, "name_display": "Same Name", "team_name_abbr": "DDD", "games": 9, "player_href": "/p/s2"},
    ])


def test_traded_players_keep_the_combined_row_and_namesakes_stay_apart():
    out = data.from_bref(bref_rows(), "NBA", "2026-27")
    t = out[out.player == "Traded Guy"]
    assert len(t) == 1 and t.iloc[0]["team"] == "2 teams" and t.iloc[0]["g"] == 20
    assert (out.player == "Same Name").sum() == 2
    assert out.iloc[0]["drb"] == 40


def test_mojibake_repair():
    assert data.fix_mojibake("Luka DonÄ\x8diÄ\x87") == "Luka Dončić"
    assert data.fix_mojibake("Nikola Jokić") == "Nikola Jokić"


def test_shrinkage_pulls_small_samples_to_the_league_mean():
    s = F.shrink(pd.Series([5.0, 500.0]), pd.Series([10.0, 1000.0]), prior_mean=0.36, prior_n=60)
    assert abs(s[0] - 0.36) < abs(0.5 - 0.36)          # 5/10 pulled most of the way back
    assert abs(s[1] - 0.5) < 0.02                       # 500/1000 barely moves


def test_raw_features_math():
    df = pd.DataFrame([{"mp": 360, "g": 10, "fgm": 50, "fga": 100, "fg3m": 20, "fg3a": 50, "ftm": 30, "fta": 40,
                        "trb": 50, "ast": 30, "stl": 10, "blk": 5, "tov": 15, "pf": 20, "pts": 150}] * 3)
    f = F.raw_features(df).iloc[0]
    assert f["fga36"] == pytest.approx(10.0)
    assert f["three_rate"] == pytest.approx(0.5) and f["ft_rate"] == pytest.approx(0.4)
    assert f["ts"] == pytest.approx(150 / (2 * (100 + 0.44 * 40)))   # league mean = own TS, so shrink is a no-op


def test_standardize_is_within_league_and_filters_small_samples():
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({"mp": rng.uniform(100, 900, n), "g": 20, "fga": rng.uniform(50, 300, n)})
    for c, scale in {"fgm": .45, "fg3a": .35, "fta": .25, "trb": .3, "ast": .2, "stl": .03, "blk": .03,
                     "tov": .08, "pf": .1}.items():
        df[c] = df["fga"] * scale * rng.uniform(.5, 1.5, n)
    df["fg3m"], df["ftm"] = df["fg3a"] * rng.uniform(.25, .45, n), df["fta"] * rng.uniform(.6, .9, n)
    df["pts"] = 2 * df["fgm"] + df["fg3m"] + df["ftm"]
    players, z = F.standardize(df, "NBA")
    assert (players["mp"] >= F.MIN_MINUTES["NBA"]).all()
    unweighted = z / pd.Series(F.WEIGHTS)
    assert np.allclose(unweighted.mean(), 0, atol=1e-9) and np.allclose(unweighted.std(ddof=0), 1, atol=1e-9)


def test_archetype_names_follow_the_templates():
    cents = np.array([[M.TEMPLATES[n].get(f, 0.0) for f in F.FEATURES] for n in M.TEMPLATES])
    shuffled = cents[::-1]
    assert M.name_clusters(shuffled) == list(M.TEMPLATES)[::-1]


def test_next_man_up_search():
    players = pd.DataFrame({"player": ["A", "B", "C", "D"], "team": ["X", "X", "Y", "Z"],
                            "league": ["NBA", "NBA", "NBA", "G League"], "season": "s",
                            "mp": [800, 300, 700, 500], "g": [20, 20, 20, 20]})
    Z = pd.DataFrame([[0, 0], [0.1, 0], [1, 1], [0.05, 0]], columns=["a", "b"])
    ix = StyleIndex(players, Z)
    nba = ix.next_man_up("A", k=3)
    assert "A" not in set(nba.player) and nba.iloc[0].player == "B"
    assert list(ix.next_man_up("A", exclude_team=True, k=2).player) == ["C"]
    assert list(ix.next_man_up("A", pool=["G League"], k=1).player) == ["D"]
    assert ix.next_man_up("A", max_minutes_share=0.5, k=3).player.tolist() == ["B"]
    with pytest.raises(KeyError):
        ix.next_man_up("Nobody")
