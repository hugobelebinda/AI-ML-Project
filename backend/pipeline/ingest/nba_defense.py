"""Fetch team defensive ratings from stats.nba.com via nba_api."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
from nba_api.stats.endpoints import leaguedashteamstats

from backend.pipeline.config import TEAM_DEFENSE_FILE


def _season_strings(start_year: int, end_year: int) -> list[str]:
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(start_year, end_year + 1)]


def fetch_team_defense_ratings(
    start_year: int = 1996,
    end_year: int | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Download season-level opponent defensive ratings for all NBA teams."""
    if end_year is None:
        end_year = datetime.now(timezone.utc).year - 1

    frames: list[pd.DataFrame] = []
    for season in _season_strings(start_year, end_year):
        try:
            stats = leaguedashteamstats.LeagueDashTeamStats(
                season=season,
                measure_type_detailed_defense="Defense",
            )
            frame = stats.get_data_frames()[0][["TEAM_ID", "TEAM_NAME", "DEF_RATING"]]
            frame["season"] = int(season.split("-")[0])
            frames.append(frame)
        except Exception:
            continue
        time.sleep(0.6)

    if not frames:
        return pd.DataFrame(columns=["TEAM_ID", "TEAM_NAME", "DEF_RATING", "season"])

    ratings = pd.concat(frames, ignore_index=True)
    ratings = ratings.rename(columns={"TEAM_ID": "team_id", "DEF_RATING": "opp_def_rating_season"})
    ratings["opp_def_rating_season"] = pd.to_numeric(ratings["opp_def_rating_season"], errors="coerce")

    if save:
        TEAM_DEFENSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        ratings.to_parquet(TEAM_DEFENSE_FILE, index=False)

    return ratings


def load_team_defense_ratings() -> pd.DataFrame:
    if TEAM_DEFENSE_FILE.exists():
        return pd.read_parquet(TEAM_DEFENSE_FILE)
    return fetch_team_defense_ratings(save=True)


def attach_season_defense_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Join opponent season defensive rating using opponent team ID + season."""
    ratings = load_team_defense_ratings()
    if ratings.empty:
        df["opp_def_rating_season"] = df.get("opp_def_roll_5", 110.0)
        return df

    opponent_ratings = ratings.rename(
        columns={"team_id": "opponentteamId", "opp_def_rating_season": "opp_def_rating_season"}
    )[["opponentteamId", "season", "opp_def_rating_season"]]

    merged = df.merge(opponent_ratings, on=["opponentteamId", "season"], how="left")
    merged["opp_def_rating_season"] = merged["opp_def_rating_season"].fillna(
        merged.get("opp_def_roll_5", pd.Series(110.0, index=merged.index))
    )
    return merged
