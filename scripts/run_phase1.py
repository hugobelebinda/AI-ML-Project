"""Run Phase 1: ETL + feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.pipeline.etl import run_etl
from backend.pipeline.features import run_features


def main() -> None:
    print("=== Phase 1: Data Engineering ===\n")

    print("[1/2] Running ETL...")
    cleaned, seasons = run_etl(save=True)
    print(f"  Cleaned game rows:  {len(cleaned):,}")
    print(f"  Season summary rows: {len(seasons):,}")
    print(f"  Unique players:      {cleaned['player_name'].nunique():,}")
    print(f"  Date range:          {cleaned['game_date'].min()} -> {cleaned['game_date'].max()}")

    print("\n[2/2] Engineering features...")
    featured = run_features(cleaned_df=cleaned, save=True)
    print(f"  Featured game rows:  {len(featured):,}")

    sample = featured.nlargest(5, "game_date")[
        ["player_name", "game_date", "PTS", "TS_PCT", "safety_index", "form_lag_pts"]
    ]
    print("\nSample output (most recent games):")
    print(sample.to_string(index=False))
    print("\nPhase 1 complete. Outputs saved to data/processed/")


if __name__ == "__main__":
    main()
