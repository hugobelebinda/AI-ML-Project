"""Merge extended player stats and team-level context from Kaggle CSVs."""

from __future__ import annotations

import pandas as pd

from backend.pipeline.config import (
    EXTENDED_COLUMN_MAP,
    EXTENDED_STAT_COLUMNS,
    PLAYER_STATS_EXTENDED_FILE,
    PROCESSED_DATA_DIR,
    TEAM_DEFENSE_FILE,
    TEAM_ROLLING_FILE,
    TEAM_ROLLING_WINDOW,
    TEAM_STATS_FILE,
)
from backend.pipeline.ingest.nba_defense import attach_season_defense_ratings, fetch_team_defense_ratings
from backend.pipeline.ingest.odds import build_player_game_odds_lookup, fetch_current_odds, load_cached_odds


def load_extended_player_stats() -> pd.DataFrame:
    """Load advanced per-game player metrics (1996+)."""
    if not PLAYER_STATS_EXTENDED_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {PLAYER_STATS_EXTENDED_FILE}")

    usecols = ["personId", "gameId", *EXTENDED_STAT_COLUMNS]
    extended = pd.read_csv(PLAYER_STATS_EXTENDED_FILE, usecols=usecols, low_memory=False)
    extended = extended.rename(columns={"personId": "player_id", "gameId": "game_id"})
    extended = extended.rename(columns=EXTENDED_COLUMN_MAP)

    for col in EXTENDED_COLUMN_MAP.values():
        extended[col] = pd.to_numeric(extended[col], errors="coerce")

    return extended.drop_duplicates(subset=["player_id", "game_id"])


def merge_extended_player_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join advanced player metrics onto cleaned game logs."""
    extended = load_extended_player_stats()
    merged = df.merge(extended, on=["player_id", "game_id"], how="left")
    for col in EXTENDED_COLUMN_MAP.values():
        merged[col] = merged[col].fillna(0.0)
    return merged


def build_team_rolling_features(save: bool = True) -> pd.DataFrame:
    """
    Compute lagged team defensive and pace proxies from TeamStatistics.csv.

    opp_def_roll_5  — rolling avg points allowed by this team (shifted).
    pace_roll_5     — rolling avg combined game total (shifted).
    """
    if not TEAM_STATS_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {TEAM_STATS_FILE}")

    teams = pd.read_csv(
        TEAM_STATS_FILE,
        usecols=["gameId", "teamId", "gameDate", "teamScore", "opponentScore"],
        low_memory=False,
    )
    teams = teams.rename(
        columns={
            "gameId": "game_id",
            "teamId": "team_id",
            "gameDate": "game_date",
        }
    )
    teams["game_date"] = pd.to_datetime(teams["game_date"], errors="coerce")
    teams["pts_allowed"] = pd.to_numeric(teams["opponentScore"], errors="coerce")
    teams["game_total"] = pd.to_numeric(teams["teamScore"], errors="coerce") + teams["pts_allowed"]
    teams = teams.sort_values(["team_id", "game_date", "game_id"])

    grouped = teams.groupby("team_id", group_keys=False)
    teams["opp_def_roll_5"] = grouped["pts_allowed"].transform(
        lambda series: series.shift(1).rolling(TEAM_ROLLING_WINDOW, min_periods=1).mean()
    )
    teams["pace_roll_5"] = grouped["game_total"].transform(
        lambda series: series.shift(1).rolling(TEAM_ROLLING_WINDOW, min_periods=1).mean()
    )

    rolling = teams[["game_id", "team_id", "opp_def_roll_5", "pace_roll_5"]].copy()

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        rolling.to_parquet(TEAM_ROLLING_FILE, index=False)

    return rolling


def load_team_rolling_features() -> pd.DataFrame:
    if TEAM_ROLLING_FILE.exists():
        return pd.read_parquet(TEAM_ROLLING_FILE)
    return build_team_rolling_features(save=True)


def attach_team_context(df: pd.DataFrame) -> pd.DataFrame:
    """Join lagged opponent and team pace/defense context."""
    rolling = load_team_rolling_features()
    opponent_context = rolling.rename(
        columns={
            "team_id": "opponentteamId",
            "pace_roll_5": "opp_pace_roll_5",
        }
    )[["game_id", "opponentteamId", "opp_def_roll_5", "opp_pace_roll_5"]]

    team_context = rolling.rename(
        columns={
            "team_id": "playerteamId",
            "pace_roll_5": "team_pace_roll_5",
        }
    )[["game_id", "playerteamId", "team_pace_roll_5"]]

    merged = df.merge(opponent_context, on=["game_id", "opponentteamId"], how="left")
    merged = merged.merge(team_context, on=["game_id", "playerteamId"], how="left")

    for col in ["opp_def_roll_5", "opp_pace_roll_5", "team_pace_roll_5"]:
        merged[col] = merged[col].fillna(merged[col].median())

    return merged


def attach_odds_context(df: pd.DataFrame) -> pd.DataFrame:
    """Join betting lines when cached; otherwise use pace-based game total proxy."""
    odds_df = load_cached_odds()
    if odds_df.empty:
        try:
            odds_df = fetch_current_odds(save=True)
        except Exception:
            odds_df = pd.DataFrame()

    enriched = build_player_game_odds_lookup(df, odds_df)
    enriched["spread_home"] = pd.to_numeric(enriched["spread_home"], errors="coerce").fillna(0.0)
    enriched["game_total_ou"] = pd.to_numeric(enriched["game_total_ou"], errors="coerce")
    pace_proxy = enriched["team_pace_roll_5"].fillna(0) + enriched["opp_pace_roll_5"].fillna(0)
    enriched["game_total_ou"] = enriched["game_total_ou"].fillna(pace_proxy)
    return enriched


def enrich_player_games(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all extended CSV and external enrichments to cleaned player game logs."""
    if not TEAM_DEFENSE_FILE.exists():
        fetch_team_defense_ratings(save=True)

    enriched = merge_extended_player_stats(df)
    enriched = attach_team_context(enriched)
    enriched = attach_season_defense_ratings(enriched)
    enriched = attach_odds_context(enriched)
    return enriched
