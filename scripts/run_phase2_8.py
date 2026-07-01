"""Run Phase 2.8: memory-safe sidecar joins + retrain (no full parquet rebuild)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.config import (
    FEATURED_GAMES_FILE,
    MIN_ROLLING_MP_FOR_TRAINING,
    MODEL_ARTIFACT_FILE,
    TRAINING_METRICS_FILE,
)
from backend.pipeline.sidecars import build_all_sidecars
from backend.pipeline.train import train_model
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.8 memory-safe pipeline")
    parser.add_argument(
        "--skip-pbp",
        action="store_true",
        help="Skip PlayByPlay aggregation (faster, less RAM)",
    )
    parser.add_argument(
        "--skip-tune",
        action="store_true",
        help="Skip hyperparameter search (faster retrain)",
    )
    args = parser.parse_args()

    print("=== Phase 2.8: Sidecars + Retrain (memory-safe) ===\n")

    print("[1/4] Building lightweight sidecar tables...")
    build_all_sidecars(include_pbp=not args.skip_pbp)
    print("  Sidecars saved to data/processed/sidecars/")

    print("\n[2/4] Refreshing live odds cache (if API key available)...")
    try:
        from backend.pipeline.ingest.odds import fetch_and_cache_odds

        odds = fetch_and_cache_odds(save=True, append_history=True)
        print(f"  Cached {len(odds)} upcoming game lines")
    except Exception as exc:
        print(f"  Skipped live odds fetch: {exc}")

    if not FEATURED_GAMES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {FEATURED_GAMES_FILE}. Run phase 2.7 once to build featured games."
        )

    print(f"\n[3/4] Loading existing featured games (no rebuild): {FEATURED_GAMES_FILE.name}")
    featured = pd.read_parquet(FEATURED_GAMES_FILE)
    print(f"  Rows loaded: {len(featured):,}")

    print(f"\n[4/4] Retraining two-stage model (rotation >= {MIN_ROLLING_MP_FOR_TRAINING} min)...")
    _, metrics, importances = train_model(
        featured_df=featured,
        save=True,
        tune_hyperparameters=not args.skip_tune,
    )

    print(f"\nResults (test seasons {metrics.test_start_season}-{metrics.test_end_season}):")
    print(f"  Train rows:    {metrics.train_rows:,}")
    print(f"  Test rows:     {metrics.test_rows:,}")
    print(f"  MAE (PTS):     {metrics.mae:.3f}")
    print(f"  RMSE:          {metrics.rmse:.3f}")
    print(f"  R²:            {metrics.r2:.3f}")
    print(f"  MAE (minutes): {metrics.mae_minutes:.2f}")
    if metrics.mae_ast is not None:
        print(f"  MAE (AST):     {metrics.mae_ast:.2f}")
    if metrics.mae_reb is not None:
        print(f"  MAE (REB):     {metrics.mae_reb:.2f}")

    print("\nTop 5 feature importances:")
    for item in importances[:5]:
        print(f"  {item['feature']}: {item['importance']:.4f}")

    print(f"\nModel saved:   {MODEL_ARTIFACT_FILE}")
    print(f"Metrics saved: {TRAINING_METRICS_FILE}")
    print("\nPhase 2.8 complete.")


if __name__ == "__main__":
    main()
