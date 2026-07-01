"""Phase 3 — inference helpers for the FastAPI layer."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from backend.pipeline.config import (
    FEATURED_GAMES_FILE,
    MODEL_ARTIFACT_FILE,
    TRAINING_METRICS_FILE,
)
from backend.pipeline.train import (
    load_model_artifact,
    predict_player_stats,
    prepare_inference_features,
)

HISTORICAL_GAMES = 20  # legacy fallback if season column missing
CONFIDENCE_Z = 1.96


def _season_label(season_year: int) -> str:
    """NBA season label, e.g. 2025 → '2025-26'."""
    return f"{season_year}-{str(season_year + 1)[-2:]}"


def _historical_scoring(player_rows: pd.DataFrame) -> tuple[list[dict], int | None, str | None]:
    """All played games from the player's most recent NBA season."""
    history = player_rows.sort_values("game_date")
    if history.empty:
        return [], None, None

    latest = history.iloc[-1]
    if "season" not in history.columns or pd.isna(latest.get("season")):
        subset = history.tail(HISTORICAL_GAMES)
        season_year = None
        season_label = None
    else:
        season_year = int(latest["season"])
        subset = history.loc[history["season"] == season_year]
        season_label = _season_label(season_year)

    records: list[dict] = []
    for game_num, (_, row) in enumerate(subset.iterrows(), start=1):
        game_date = row["game_date"]
        date_str = game_date.date().isoformat() if hasattr(game_date, "date") else str(game_date)
        records.append(
            {
                "date": date_str,
                "pts": float(row["PTS"]),
                "ast": float(row.get("AST", 0)),
                "reb": float(row.get("REB", 0)),
                "game": game_num,
            }
        )
    return records, season_year, season_label


def _confidence_interval(predicted: float, residual_std: float) -> dict[str, float]:
    margin = CONFIDENCE_Z * residual_std
    return {
        "low": round(max(0.0, predicted - margin), 1),
        "high": round(predicted + margin, 1),
    }


def load_featured_games() -> pd.DataFrame:
    if not FEATURED_GAMES_FILE.exists():
        raise FileNotFoundError(f"Missing featured games: {FEATURED_GAMES_FILE}")
    return pd.read_parquet(FEATURED_GAMES_FILE)


def load_training_metrics() -> dict[str, Any]:
    if TRAINING_METRICS_FILE.exists():
        return json.loads(TRAINING_METRICS_FILE.read_text())
    return {}


def list_player_names(featured_df: pd.DataFrame) -> list[str]:
    return sorted(featured_df["player_name"].dropna().unique().tolist())


def _true_shooting_pct(row: pd.Series) -> float:
    if "rolling_ts_3g" in row.index and pd.notna(row["rolling_ts_3g"]):
        return float(row["rolling_ts_3g"])
    if "TS_PCT" in row.index and pd.notna(row["TS_PCT"]):
        return float(row["TS_PCT"])
    return 0.0


def _feature_impacts(artifact: dict[str, Any], limit: int = 10) -> list[dict[str, float]]:
    importances = artifact.get("feature_importances") or []
    impacts: list[dict[str, float]] = []
    for item in importances[:limit]:
        impacts.append(
            {
                "feature": item["feature"],
                "impact": round(float(item.get("importance", item.get("impact", 0.0))), 4),
            }
        )
    return impacts


def build_prediction_response(
    player_name: str,
    artifact: dict[str, Any] | None = None,
    featured_df: pd.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    refresh_injuries: bool = True,
    refresh_odds: bool = True,
) -> dict[str, Any]:
    """Build the full JSON payload for GET /api/predict."""
    model = artifact or load_model_artifact()
    games = featured_df if featured_df is not None else load_featured_games()
    training_metrics = metrics if metrics is not None else load_training_metrics()
    artifact_metrics = model.get("metrics", {})

    player_rows = games.loc[games["player_name"] == player_name]
    if player_rows.empty:
        raise ValueError(f"Player not found: {player_name}")

    latest = player_rows.sort_values("game_date").iloc[-1]
    features = prepare_inference_features(
        player_name,
        featured_df=games,
        refresh_injuries=refresh_injuries,
        refresh_odds=refresh_odds,
    )
    predictions = predict_player_stats(model, features)
    predicted_pts = round(float(predictions["pts"]), 1)
    predicted_ast = round(float(predictions.get("ast", 0)), 1) if "ast" in predictions else None
    predicted_reb = round(float(predictions.get("reb", 0)), 1) if "reb" in predictions else None

    residual_pts = float(training_metrics.get("residual_std") or artifact_metrics.get("residual_std") or 6.6)
    residual_ast = float(
        training_metrics.get("residual_std_ast") or artifact_metrics.get("residual_std_ast") or 2.2
    )
    residual_reb = float(
        training_metrics.get("residual_std_reb") or artifact_metrics.get("residual_std_reb") or 2.5
    )

    pts_ci = _confidence_interval(predicted_pts, residual_pts)
    confidence_intervals = {"pts": pts_ci}
    if predicted_ast is not None:
        confidence_intervals["ast"] = _confidence_interval(predicted_ast, residual_ast)
    if predicted_reb is not None:
        confidence_intervals["reb"] = _confidence_interval(predicted_reb, residual_reb)

    usage_rate = latest.get("rolling_usage_3g")
    if pd.isna(usage_rate):
        usage_rate = latest.get("usage_pct", 0.0)
    safety_index = latest.get("safety_index")
    if pd.isna(safety_index):
        safety_index = latest.get("form_lag_safety", 0.0)

    usage_val = float(usage_rate or 0.0)
    if usage_val <= 1:
        usage_val *= 100

    historical, season_year, season_label = _historical_scoring(player_rows)

    stat_line = {"pts": predicted_pts}
    if predicted_ast is not None:
        stat_line["ast"] = predicted_ast
    if predicted_reb is not None:
        stat_line["reb"] = predicted_reb
    if all(k in stat_line for k in ("pts", "ast", "reb")):
        stat_line["pra"] = round(stat_line["pts"] + stat_line["ast"] + stat_line["reb"], 1)

    return {
        "player": player_name,
        "predicted_pts": predicted_pts,
        "predicted_ast": predicted_ast,
        "predicted_reb": predicted_reb,
        "stat_line": stat_line,
        "confidence_interval": pts_ci,
        "confidence_intervals": confidence_intervals,
        "true_shooting_pct": round(_true_shooting_pct(latest), 3),
        "profile": {
            "position": str(latest.get("Pos", "UNK")),
            "team": str(latest.get("Tm", "—")),
            "usage_rate": round(usage_val, 1),
            "safety_index": round(float(safety_index or 0.0), 2),
        },
        "model_type": model.get("model_type", "two_stage_mp_multi"),
        "model_label": "HistGradientBoostingRegressor",
        "feature_impacts": _feature_impacts(model),
        "historical_scoring": historical,
        "historical_season": season_year,
        "historical_season_label": season_label,
        "historical_games_count": len(historical),
        "last_game_date": latest["game_date"].date().isoformat()
        if hasattr(latest["game_date"], "date")
        else str(latest["game_date"]),
        "model_mae": training_metrics.get("mae"),
        "model_mae_ast": training_metrics.get("mae_ast") or artifact_metrics.get("mae_ast"),
        "model_mae_reb": training_metrics.get("mae_reb") or artifact_metrics.get("mae_reb"),
    }


def ensure_model_artifact() -> dict[str, Any]:
    if not MODEL_ARTIFACT_FILE.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_ARTIFACT_FILE}")
    return load_model_artifact()
