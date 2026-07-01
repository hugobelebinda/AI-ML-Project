"""Phase 3 — FastAPI server for NBA Performance Sentinel."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import (
    build_prediction_response,
    ensure_model_artifact,
    list_player_names,
    load_featured_games,
    load_training_metrics,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + featured data once; optionally refresh external caches."""
    logger.info("Loading model artifact and featured games...")
    app.state.artifact = ensure_model_artifact()
    app.state.featured_df = load_featured_games()
    app.state.metrics = load_training_metrics()
    app.state.player_names = list_player_names(app.state.featured_df)
    logger.info("Ready — %s players loaded", f"{len(app.state.player_names):,}")

    _refresh_external_caches()
    yield


def _refresh_external_caches() -> None:
    try:
        from backend.pipeline.ingest.injuries import fetch_current_injuries

        injuries = fetch_current_injuries(save=True)
        logger.info("Injury cache refreshed (%s rows)", len(injuries))
    except Exception as exc:
        logger.warning("Injury refresh skipped: %s", exc)

    try:
        from backend.pipeline.ingest.odds import fetch_and_cache_odds

        odds = fetch_and_cache_odds(save=True, append_history=True)
        logger.info("Odds cache refreshed (%s games)", len(odds))
    except Exception as exc:
        logger.warning("Odds refresh skipped: %s", exc)


app = FastAPI(
    title="NBA Performance Sentinel",
    description="Predict NBA player scoring for upcoming games.",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    metrics = getattr(app.state, "metrics", {})
    return {
        "status": "ok",
        "players_loaded": len(getattr(app.state, "player_names", [])),
        "model_type": getattr(app.state, "artifact", {}).get("model_type"),
        "pipeline": {
            "train_rows": metrics.get("train_rows"),
            "feature_count": len(
                getattr(app.state, "artifact", {}).get("numeric_features", [])
            )
            + len(getattr(app.state, "artifact", {}).get("categorical_features", [])),
            "train_end_season": metrics.get("train_end_season"),
            "test_start_season": metrics.get("test_start_season"),
            "test_end_season": metrics.get("test_end_season"),
            "model_mae": metrics.get("mae"),
        },
    }


@app.get("/api/players")
def get_players(q: str | None = Query(default=None, description="Optional name filter")) -> dict[str, list[str]]:
    names: list[str] = app.state.player_names
    if q:
        needle = q.strip().lower()
        names = [name for name in names if needle in name.lower()]
    return {"players": names}


@app.get("/api/predict")
def predict_player(
    player: str = Query(..., description="Full player name"),
    refresh: bool = Query(
        default=True,
        description="Refresh live injury and odds caches before predicting",
    ),
) -> dict[str, Any]:
    if not player.strip():
        raise HTTPException(status_code=400, detail="Player name is required")

    if player not in app.state.player_names:
        raise HTTPException(status_code=404, detail=f"Player not found: {player}")

    try:
        return build_prediction_response(
            player_name=player,
            artifact=app.state.artifact,
            featured_df=app.state.featured_df,
            metrics=app.state.metrics,
            refresh_injuries=refresh,
            refresh_odds=refresh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed for %s", player)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
