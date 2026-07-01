# NBA Performance Sentinel

End-to-end NBA player performance prediction dashboard.

## Project layout

```
data/raw/          # Kaggle source CSVs (local only, gitignored)
data/processed/    # ETL + feature outputs (gitignored)
backend/pipeline/  # Python ML pipeline
scripts/           # Phase runners
```

See [PHASES.md](PHASES.md) for the full build roadmap.

## Quick start — Phase 1

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_phase1.py
```

## Quick start — Phase 2

```bash
python scripts/run_phase2.py
```

## Quick start — Phase 2.5 (extended CSVs)

Re-ETL with `PlayerStatisticsExtended` + `TeamStatistics`, then retrain:

```bash
python scripts/run_phase2_6.py
```

Copy `.env.example` to `.env` and add your Odds API key before running Phase 2.6+.

## Quick start — Phase 2.8 (latest, memory-safe)

```bash
python scripts/run_phase2_8.py           # full sidecars + retrain
python scripts/run_phase2_8.py --skip-pbp --skip-tune   # fastest
```

## Quick start — Phase 3 (API)

Requires Phase 2.8 model artifact and `data/processed/featured_games.parquet`.

```bash
python scripts/run_api.py
# http://127.0.0.1:8000/docs
```

## Quick start — Phase 4 (Frontend)

Requires the API running on port 8000.

```bash
cd frontend
npm install
npm run dev
# http://127.0.0.1:5173
```
