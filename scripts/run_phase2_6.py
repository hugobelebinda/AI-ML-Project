"""Run Phase 2.6: external data ingest (odds, injuries, nba_api) + retrain."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.config import MIN_ROLLING_MP_FOR_TRAINING, MODEL_ARTIFACT_FILE, TRAINING_METRICS_FILE
from backend.pipeline.etl import run_etl
from backend.pipeline.features import run_features
from backend.pipeline.ingest.injuries import fetch_current_injuries
from backend.pipeline.ingest.nba_defense import fetch_team_defense_ratings
from backend.pipeline.ingest.odds import fetch_current_odds
from backend.pipeline.train import train_model


def main() -> None:
    print("=== Phase 2.6: External Data + Retrain ===\n")

    print("[1/5] Fetching Odds API lines...")
    try:
        odds = fetch_current_odds(save=True)
        print(f"  Cached {len(odds)} upcoming odds snapshots")
    except Exception as exc:
        print(f"  Odds fetch skipped: {exc}")

    print("\n[2/5] Scraping current injury report...")
    try:
        injuries = fetch_current_injuries(save=True)
        print(f"  Cached {len(injuries)} injury records")
    except Exception as exc:
        print(f"  Injury scrape skipped: {exc}")

    print("\n[3/5] Fetching NBA team defensive ratings (nba_api)...")
    defense = fetch_team_defense_ratings(save=True)
    print(f"  Cached {len(defense)} team-season defensive ratings")

    print("\n[4/5] Re-running ETL + feature engineering...")
    cleaned, _ = run_etl(save=True)
    featured = run_features(cleaned_df=cleaned, save=True)
    print(f"  Featured rows: {len(featured):,}")

    print(f"\n[5/5] Retraining (rotation filter: >= {MIN_ROLLING_MP_FOR_TRAINING} min rolling avg)...")
    _, metrics, importances = train_model(featured_df=featured, save=True)

    print(f"\n  Train rows (season <= {metrics.train_end_season}): {metrics.train_rows:,}")
    print(f"  Test rows  (season >  {metrics.train_end_season}): {metrics.test_rows:,}")
    print(f"\n  MAE:          {metrics.mae:.3f} points")
    print(f"  RMSE:         {metrics.rmse:.3f} points")
    print(f"  R²:           {metrics.r2:.3f}")
    print(f"  Residual σ:   {metrics.residual_std:.3f} points")

    print("\nTop 5 feature importances:")
    for item in importances[:5]:
        print(f"  {item['feature']}: {item['importance']:.4f}")

    print(f"\nModel saved:   {MODEL_ARTIFACT_FILE}")
    print(f"Metrics saved: {TRAINING_METRICS_FILE}")
    print("\nPhase 2.6 complete.")


if __name__ == "__main__":
    main()
