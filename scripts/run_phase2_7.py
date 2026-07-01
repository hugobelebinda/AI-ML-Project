"""Run Phase 2.7: advanced free features + two-stage model + hyperparameter tuning."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.availability import build_availability_calendar
from backend.pipeline.config import MIN_ROLLING_MP_FOR_TRAINING, MODEL_ARTIFACT_FILE, TRAINING_METRICS_FILE
from backend.pipeline.etl import run_etl
from backend.pipeline.features import run_features
from backend.pipeline.ingest.injuries import fetch_current_injuries
from backend.pipeline.ingest.nba_defense import fetch_team_defense_ratings
from backend.pipeline.ingest.odds import fetch_current_odds
from backend.pipeline.train import train_model


def main() -> None:
    print("=== Phase 2.7: Advanced Features + Two-Stage Model ===\n")

    print("[1/6] Refreshing external caches (odds, injuries, defense)...")
    try:
        fetch_current_odds(save=True)
    except Exception as exc:
        print(f"  Odds: skipped ({exc})")
    try:
        injuries = fetch_current_injuries(save=True)
        print(f"  Injuries: {len(injuries)} records")
    except Exception as exc:
        print(f"  Injuries: skipped ({exc})")
    defense = fetch_team_defense_ratings(save=True)
    print(f"  Defense ratings: {len(defense)} rows")

    print("\n[2/6] Building historical availability calendar from DNP rows...")
    calendar = build_availability_calendar(save=True)
    print(f"  Calendar rows: {len(calendar):,}")

    print("\n[3/6] Re-running ETL...")
    cleaned, _ = run_etl(save=True)
    print(f"  Cleaned rows: {len(cleaned):,}")

    print("\n[4/6] Engineering advanced features (EWMA, multi-window, starter, playoff)...")
    featured = run_features(cleaned_df=cleaned, save=True)
    print(f"  Featured rows: {len(featured):,}")

    print(f"\n[5/6] Tuning + training two-stage model (rotation >= {MIN_ROLLING_MP_FOR_TRAINING} min)...")
    _, metrics, importances = train_model(featured_df=featured, save=True, tune_hyperparameters=True)

    print(f"\n[6/6] Results (test season > {metrics.train_end_season}):")
    print(f"  Train rows:       {metrics.train_rows:,}")
    print(f"  Test rows:        {metrics.test_rows:,}")
    print(f"  MAE (PTS):        {metrics.mae:.3f}")
    print(f"  RMSE:             {metrics.rmse:.3f}")
    print(f"  R²:               {metrics.r2:.3f}")
    print(f"  MAE (minutes):    {metrics.mae_minutes:.2f}")
    print(f"  MAE (pts/min):    {metrics.mae_pts_per_min:.3f}")

    print("\nTop 5 feature importances (minutes stage):")
    for item in importances[:5]:
        print(f"  {item['feature']}: {item['importance']:.4f}")

    print(f"\nModel saved:   {MODEL_ARTIFACT_FILE}")
    print(f"Metrics saved: {TRAINING_METRICS_FILE}")
    print("\nPhase 2.7 complete.")


if __name__ == "__main__":
    main()
