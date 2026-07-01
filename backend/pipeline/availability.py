"""Historical player availability features mined from raw game logs (DNP rows)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.pipeline.config import AVAILABILITY_FILE, PLAYER_STATS_FILE, PROCESSED_DATA_DIR


def _count_missed_last_14d(group: pd.DataFrame) -> pd.Series:
    """Count DNP rows in the 14 calendar days before each game (current game excluded)."""
    dates = group["game_date"].to_numpy()
    missed = group["is_dnp"].to_numpy(dtype=int)
    counts: list[int] = []
    for index in range(len(dates)):
        if index == 0:
            counts.append(0)
            continue
        cutoff = dates[index] - np.timedelta64(14, "D")
        prior = (dates[:index] >= cutoff) & (dates[:index] < dates[index])
        counts.append(int(missed[:index][prior].sum()))
    return pd.Series(counts, index=group.index)


def build_availability_calendar(save: bool = True) -> pd.DataFrame:
    """
    Build per-player game calendar including DNP appearances.

    Uses the full raw box score file so missed games are visible before each
    played game (something the cleaned played-only table cannot provide).
    """
    raw = pd.read_csv(
        PLAYER_STATS_FILE,
        usecols=["personId", "gameDate", "comment", "numMinutes"],
        low_memory=False,
    )
    raw = raw.rename(columns={"personId": "player_id", "gameDate": "game_date"})
    raw["game_date"] = pd.to_datetime(raw["game_date"], errors="coerce")
    raw = raw.dropna(subset=["game_date"])

    comment = raw["comment"].fillna("")
    minutes = pd.to_numeric(raw["numMinutes"], errors="coerce").fillna(0)
    raw["is_dnp"] = comment.str.contains("DNP", case=False, regex=False) | (minutes <= 0)
    raw["played"] = (~raw["is_dnp"]).astype(int)

    calendar = (
        raw.groupby(["player_id", "game_date"], as_index=False)
        .agg(is_dnp=("is_dnp", "max"), played=("played", "max"))
        .sort_values(["player_id", "game_date"])
    )

    grouped = calendar.groupby("player_id", group_keys=False)
    calendar["games_missed_last_14d"] = grouped.apply(_count_missed_last_14d).reset_index(
        level=0, drop=True
    )
    calendar["availability_rate_10g"] = grouped["played"].transform(
        lambda series: series.shift(1).rolling(window=10, min_periods=1).mean()
    )
    calendar[["games_missed_last_14d", "availability_rate_10g"]] = calendar[
        ["games_missed_last_14d", "availability_rate_10g"]
    ].fillna(0.0)

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        calendar.to_parquet(AVAILABILITY_FILE, index=False)

    return calendar


def load_availability_calendar() -> pd.DataFrame:
    if AVAILABILITY_FILE.exists():
        return pd.read_parquet(AVAILABILITY_FILE)
    return build_availability_calendar(save=True)


def attach_availability_features(df: pd.DataFrame) -> pd.DataFrame:
    """Join DNP-derived availability metrics onto played game rows."""
    calendar = load_availability_calendar()
    features = calendar[
        ["player_id", "game_date", "games_missed_last_14d", "availability_rate_10g"]
    ]
    merged = df.merge(features, on=["player_id", "game_date"], how="left")
    merged["games_missed_last_14d"] = merged["games_missed_last_14d"].fillna(0.0)
    merged["availability_rate_10g"] = merged["availability_rate_10g"].fillna(1.0)
    return merged
