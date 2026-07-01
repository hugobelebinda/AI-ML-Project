"""Run Phase 2: model training and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.config import MODEL_ARTIFACT_FILE, TRAINING_METRICS_FILE
from backend.pipeline.train import train_model


def main() -> None:
    print("=== Phase 2: Machine Learning ===\n")
    print("Training HistGradientBoostingRegressor (chronological split)...")

    _, metrics, importances = train_model(save=True)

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
    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
