"""Phase 1b — Vectorized sabermetric feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.pipeline.availability import attach_availability_features
from backend.pipeline.config import (
    CLEANED_GAMES_FILE,
    EWMA_SPAN,
    FEATURED_GAMES_FILE,
    PROCESSED_DATA_DIR,
    ROLLING_WINDOWS,
)
from backend.pipeline.etl import run_etl
from backend.pipeline.ingest.injuries import attach_injury_flags

LAG_METRIC_COLUMNS = [
    "PTS",
    "TS_PCT",
    "safety_index",
    "MP",
    "usage_pct",
    "pace",
    "possessions",
    "pie",
]


def compute_true_shooting_pct(
    pts: np.ndarray,
    fga: np.ndarray,
    fta: np.ndarray,
) -> np.ndarray:
    denominator = 2.0 * (fga + 0.44 * fta)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.divide(pts, denominator, out=np.zeros_like(pts, dtype=float), where=denominator > 0)
    return result


def compute_safety_index(ast: np.ndarray, tov: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.divide(ast, tov, out=np.zeros_like(ast, dtype=float), where=tov != 0)
    return result


def _lagged_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).mean()


def _lagged_rolling_std(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=2).std()


def _lagged_ewma(series: pd.Series, span: int) -> pd.Series:
    return series.shift(1).ewm(span=span, adjust=False, min_periods=1).mean()


def _lagged_expanding_mean(series: pd.Series) -> pd.Series:
    return series.shift(1).expanding(min_periods=1).mean()


def add_context_flags(df: pd.DataFrame) -> pd.DataFrame:
    df["is_playoff"] = df.get("game_type", pd.Series("", index=df.index)).fillna("").str.contains(
        "Playoff", case=False, regex=False
    ).astype(int)
    df["is_starter"] = pd.to_numeric(df.get("is_starter", 0), errors="coerce").fillna(0).astype(int)
    return df


def add_schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rest days, schedule density, and home court."""
    df = df.sort_values(["player_id", "game_date", "game_id"]).copy()
    grouped = df.groupby("player_id", group_keys=False)

    df["days_rest"] = grouped["game_date"].diff().dt.days
    df["days_rest"] = df["days_rest"].fillna(df["days_rest"].median()).clip(lower=0)
    df["is_back_to_back"] = (df["days_rest"] <= 1).astype(int)
    df["home"] = pd.to_numeric(df["home"], errors="coerce").fillna(0).astype(int)

    def _games_in_last_week(dates: pd.Series) -> pd.Series:
        values: list[int] = []
        date_values = dates.to_numpy()
        for index in range(len(date_values)):
            if index == 0:
                values.append(0)
                continue
            cutoff = date_values[index] - np.timedelta64(7, "D")
            values.append(int(np.sum((date_values[:index] >= cutoff))))
        return pd.Series(values, index=dates.index)

    df["games_in_last_7_days"] = grouped["game_date"].transform(_games_in_last_week)
    return df


def add_starter_features(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("player_id", group_keys=False)
    df["starter_rate_5g"] = grouped["is_starter"].transform(
        lambda series: series.shift(1).rolling(window=5, min_periods=1).mean()
    )
    df["started_last_game"] = grouped["is_starter"].shift(1).fillna(0).astype(int)
    return df


def add_home_away_splits(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("player_id", group_keys=False)
    home_pts = np.where(df["home"] == 1, df["PTS"], np.nan)
    away_pts = np.where(df["home"] == 0, df["PTS"], np.nan)
    df["_home_pts"] = home_pts
    df["_away_pts"] = away_pts
    df["rolling_pts_home_5g"] = grouped["_home_pts"].transform(
        lambda series: series.shift(1).rolling(5, min_periods=1).mean()
    )
    df["rolling_pts_away_5g"] = grouped["_away_pts"].transform(
        lambda series: series.shift(1).rolling(5, min_periods=1).mean()
    )
    return df.drop(columns=["_home_pts", "_away_pts"])


def add_form_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling, EWMA, and career-baseline form features (pre-game only)."""
    grouped = df.groupby("player_id", group_keys=False)

    for metric in LAG_METRIC_COLUMNS:
        if metric not in df.columns:
            continue

        for window in ROLLING_WINDOWS:
            suffix = f"{window}g"
            if metric == "PTS":
                col = f"rolling_pts_{suffix}"
            elif metric == "MP":
                col = f"rolling_mp_{suffix}"
            elif metric == "TS_PCT":
                col = f"rolling_ts_{suffix}"
            elif metric == "usage_pct":
                col = f"rolling_usage_{suffix}"
            elif metric == "pace":
                col = f"rolling_pace_{suffix}"
            elif metric == "possessions":
                col = f"rolling_possessions_{suffix}"
            elif metric == "pie":
                col = f"rolling_pie_{suffix}"
            elif metric == "safety_index":
                col = f"rolling_safety_{suffix}"
            else:
                col = f"rolling_{metric}_{suffix}"

            df[col] = grouped[metric].transform(
                lambda series, window=window: _lagged_rolling_mean(series, window)
            )

        if metric in {"PTS", "MP"}:
            prefix = "pts" if metric == "PTS" else "mp"
            df[f"ewma_{prefix}_{EWMA_SPAN}g"] = grouped[metric].transform(
                lambda series, span=EWMA_SPAN: _lagged_ewma(series, span)
            )

        if metric == "PTS":
            df["pts_volatility_5g"] = grouped["PTS"].transform(
                lambda series: _lagged_rolling_std(series, 5)
            )

        form_specs = {
            "PTS": ("career_baseline_pts", "form_lag_pts", "rolling_pts_3g"),
            "TS_PCT": ("career_baseline_ts", "form_lag_ts", "rolling_ts_3g"),
            "safety_index": ("career_baseline_safety", "form_lag_safety", "rolling_safety_3g"),
        }
        if metric not in form_specs:
            continue

        baseline_col, form_col, rolling_col = form_specs[metric]
        df[baseline_col] = grouped[metric].transform(_lagged_expanding_mean)
        df[form_col] = df[rolling_col] - df[baseline_col]

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    pts = df["PTS"].to_numpy(dtype=float)
    fga = df["FGA"].to_numpy(dtype=float)
    fta = df["FTA"].to_numpy(dtype=float)
    ast = df["AST"].to_numpy(dtype=float)
    tov = df["TOV"].to_numpy(dtype=float)

    df["TS_PCT"] = compute_true_shooting_pct(pts, fga, fta)
    df["safety_index"] = compute_safety_index(ast, tov)
    df["pts_per_min"] = pts / np.clip(df["MP"].to_numpy(dtype=float), 1.0, None)

    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    df = add_context_flags(df)
    df = add_schedule_features(df)
    df = add_starter_features(df)
    df = add_form_lag_features(df)
    df = add_home_away_splits(df)
    df = attach_availability_features(df)
    df = attach_injury_flags(df)

    numeric_fill = [
        col
        for col in df.columns
        if col.startswith(
            (
                "rolling_",
                "ewma_",
                "form_lag_",
                "career_baseline_",
                "pts_volatility_",
                "starter_rate_",
                "games_in_last_7_days",
                "games_missed_last_14d",
                "availability_rate_10g",
                "days_rest",
            )
        )
    ]
    df[numeric_fill] = df[numeric_fill].fillna(0.0)

    context_columns = [
        "opp_def_roll_5",
        "opp_pace_roll_5",
        "team_pace_roll_5",
        "opp_def_rating_season",
        "game_total_ou",
        "spread_home",
        "injury_status_code",
        "rolling_pts_home_5g",
        "rolling_pts_away_5g",
    ]
    for col in context_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    return df


def run_features(cleaned_df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    if cleaned_df is None:
        if CLEANED_GAMES_FILE.exists():
            cleaned_df = pd.read_parquet(CLEANED_GAMES_FILE)
        else:
            cleaned_df, _ = run_etl(save=True)

    if "availability_rate_10g" not in cleaned_df.columns:
        from backend.pipeline.availability import build_availability_calendar

        build_availability_calendar(save=True)

    featured = engineer_features(cleaned_df)

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(FEATURED_GAMES_FILE, index=False)

    return featured


if __name__ == "__main__":
    featured_games = run_features()
    print(f"Featured game rows: {len(featured_games):,}")
    print(
        featured_games[
            [
                "player_name",
                "game_date",
                "PTS",
                "rolling_mp_5g",
                "ewma_pts_5g",
                "starter_rate_5g",
                "games_missed_last_14d",
            ]
        ]
        .tail(5)
        .to_string(index=False)
    )
