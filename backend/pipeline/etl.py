"""Phase 1a — Data cleaning and season-level trade aggregation."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from backend.pipeline.config import (
    CLEANED_GAMES_FILE,
    MIN_SEASON_GAMES,
    PLAYER_STATS_FILE,
    PLAYERS_FILE,
    PROCESSED_DATA_DIR,
    SEASON_SUMMARY_FILE,
)
from backend.pipeline.enrich import enrich_player_games

COLUMN_MAP = {
    "personId": "player_id",
    "points": "PTS",
    "fieldGoalsAttempted": "FGA",
    "fieldGoalsMade": "FGM",
    "freeThrowsAttempted": "FTA",
    "freeThrowsMade": "FTM",
    "assists": "AST",
    "turnovers": "TOV",
    "reboundsTotal": "REB",
    "steals": "STL",
    "blocks": "BLK",
    "numMinutes": "MP",
    "playerteamName": "Tm",
    "startingPosition": "Pos",
    "gameDate": "game_date",
    "gameId": "game_id",
    "gameType": "game_type",
    "win": "win",
    "home": "home",
}

SUMMABLE_SEASON_COLUMNS = [
    "G",
    "MP",
    "PTS",
    "FGA",
    "FTA",
    "FGM",
    "FTM",
    "AST",
    "TOV",
    "REB",
    "STL",
    "BLK",
]


def parse_minutes(values: pd.Series) -> pd.Series:
    """Convert minutes from decimal floats or MM:SS strings to float minutes."""

    def _to_float(value: object) -> float:
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.floating, np.integer)):
            return float(value)

        text = str(value).strip()
        if not text:
            return np.nan

        if re.fullmatch(r"\d+:\d{2}", text):
            minutes, seconds = text.split(":")
            return float(minutes) + float(seconds) / 60.0

        try:
            return float(text)
        except ValueError:
            return np.nan

    return values.map(_to_float)


def derive_nba_season(dates: pd.Series) -> pd.Series:
    """Map game dates to NBA season label (e.g. 2023 for the 2023-24 season)."""
    parsed = pd.to_datetime(dates, errors="coerce")
    return np.where(parsed.dt.month >= 10, parsed.dt.year, parsed.dt.year - 1)


def _build_player_name(df: pd.DataFrame) -> pd.Series:
    return df["firstName"].str.strip() + " " + df["lastName"].str.strip()


def _attach_position(df: pd.DataFrame) -> pd.DataFrame:
    players = pd.read_csv(
        PLAYERS_FILE,
        usecols=["personId", "guard", "forward", "center"],
    )

    def _position_code(row: pd.Series) -> str:
        if row["center"] == 1:
            return "C"
        if row["forward"] == 1:
            return "F"
        if row["guard"] == 1:
            return "G"
        return "UNK"

    players["roster_pos"] = players.apply(_position_code, axis=1)
    players = players.rename(columns={"personId": "player_id"})

    merged = df.merge(players[["player_id", "roster_pos"]], on="player_id", how="left")
    merged["Pos"] = merged["Pos"].replace("", np.nan)
    merged["Pos"] = merged["Pos"].fillna(merged["roster_pos"]).fillna("UNK")
    return merged.drop(columns=["roster_pos"])


def load_raw_player_games() -> pd.DataFrame:
    if not PLAYER_STATS_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {PLAYER_STATS_FILE}")

    df = pd.read_csv(PLAYER_STATS_FILE, low_memory=False)
    df["is_starter"] = df["startingPosition"].fillna("").astype(str).str.strip().ne("")
    df["player_name"] = _build_player_name(df)
    df = df.rename(columns=COLUMN_MAP)
    df = _attach_position(df)
    return df


def _drop_non_participation_rows(df: pd.DataFrame) -> pd.DataFrame:
    dnp_mask = df.get("comment", pd.Series("", index=df.index)).fillna("").str.contains(
        "DNP", case=False, regex=False
    )
    df = df.loc[~dnp_mask].copy()
    df["MP"] = parse_minutes(df["MP"])
    df = df.loc[df["MP"].fillna(0) > 0].copy()
    return df


def _standardize_types(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = ["PTS", "FGA", "FTA", "FGM", "FTM", "AST", "TOV", "REB", "STL", "BLK", "MP"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df["season"] = derive_nba_season(df["game_date"])
    df["season"] = df["season"].astype("Int64")
    return df


def aggregate_traded_player_seasons(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse multi-team season lines into a single TOT row per player-season.

  Game-level Kaggle data does not ship pre-aggregated TOT rows. This function
    builds season summaries and injects TOT rows when a player appears on
    multiple teams in the same season.
    """
    season_group = (
        df.groupby(["player_id", "player_name", "season", "Tm"], as_index=False)
        .agg(
            G=("game_id", "count"),
            MP=("MP", "sum"),
            PTS=("PTS", "sum"),
            FGA=("FGA", "sum"),
            FTA=("FTA", "sum"),
            FGM=("FGM", "sum"),
            FTM=("FTM", "sum"),
            AST=("AST", "sum"),
            TOV=("TOV", "sum"),
            REB=("REB", "sum"),
            STL=("STL", "sum"),
            BLK=("BLK", "sum"),
            Pos=("Pos", "first"),
        )
    )

    multi_team_keys = (
        season_group.groupby(["player_id", "season"])["Tm"]
        .nunique()
        .loc[lambda s: s > 1]
        .index
    )

    if len(multi_team_keys) == 0:
        return season_group

    tot_rows: list[pd.DataFrame] = []
    for player_id, season in multi_team_keys:
        subset = season_group[
            (season_group["player_id"] == player_id) & (season_group["season"] == season)
        ]
        aggregated = {
            "player_id": player_id,
            "player_name": subset["player_name"].iloc[0],
            "season": season,
            "Tm": "TOT",
            "Pos": subset["Pos"].iloc[0],
        }
        for col in SUMMABLE_SEASON_COLUMNS:
            aggregated[col] = subset[col].sum()
        tot_rows.append(pd.DataFrame([aggregated]))

    return pd.concat([season_group, *tot_rows], ignore_index=True)


def filter_low_game_seasons(df: pd.DataFrame, min_games: int = MIN_SEASON_GAMES) -> pd.DataFrame:
    """Drop game rows belonging to player-seasons with fewer than `min_games` appearances."""
    season_games = df.groupby(["player_id", "season"])["game_id"].transform("count")
    return df.loc[season_games >= min_games].copy()


def clean_player_games(df: pd.DataFrame) -> pd.DataFrame:
    df = _drop_non_participation_rows(df)
    df = _standardize_types(df)
    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    df = filter_low_game_seasons(df, MIN_SEASON_GAMES)
    return df


def run_etl(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the full ETL pipeline.

    Returns
    -------
    cleaned_games : pd.DataFrame
        Game-level records ready for feature engineering.
    season_summary : pd.DataFrame
        Season rollups with synthetic TOT rows for traded players.
    """
    raw = load_raw_player_games()
    cleaned = clean_player_games(raw)
    cleaned = enrich_player_games(cleaned)
    season_summary = aggregate_traded_player_seasons(cleaned)

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(CLEANED_GAMES_FILE, index=False)
        season_summary.to_parquet(SEASON_SUMMARY_FILE, index=False)

    return cleaned, season_summary


if __name__ == "__main__":
    games, seasons = run_etl()
    print(f"Cleaned game rows: {len(games):,}")
    print(f"Season summary rows: {len(seasons):,}")
    print(f"Unique players: {games['player_name'].nunique():,}")
    print(f"Date range: {games['game_date'].min()} -> {games['game_date'].max()}")
