# NBA Performance Sentinel — Implementation Phases

Build and validate one phase at a time before moving on.

| Phase | Scope | Status |
|-------|-------|--------|
| **1** | Data engineering — Pandas ETL + NumPy feature engineering | Complete |
| **2** | Machine learning — Scikit-Learn training pipeline (`train.py`) | Complete |
| **2.5** | Extended CSV integration + model retrain | Complete |
| **2.6** | Web data (Odds API, injuries, nba_api) + rotation filter | Complete |
| **2.7** | DNP calendar, EWMA/multi-window, two-stage model, HPO | Complete |
| **2.8** | Historical odds + unused data via memory-safe sidecars | Complete |
| **3** | API layer — FastAPI server (`app.py`) | Complete |
| **4** | Frontend — React + Tailwind + Recharts dashboard | Complete |

---

## Phase 1 — Data Engineering

**Goal:** Clean raw Kaggle game logs and compute sabermetric features.

| File | Role |
|------|------|
| `backend/pipeline/config.py` | Paths and constants |
| `backend/pipeline/etl.py` | Load, clean, trade-season aggregation, outlier filter |
| `backend/pipeline/features.py` | TS%, safety index, form-lag rolling windows |
| `scripts/run_phase1.py` | End-to-end Phase 1 runner |

**Inputs:** `data/raw/PlayerStatistics.csv`, `data/raw/Players.csv`

**Outputs:**
- `data/processed/cleaned_games.parquet`
- `data/processed/season_summary.parquet`
- `data/processed/featured_games.parquet`

**Run:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_phase1.py
```

---

## Phase 2 — ML Training

**Goal:** Train a chronological PTS regressor and serialize the pipeline.

| File | Role |
|------|------|
| `backend/pipeline/train.py` | Preprocessing, training, evaluation, model export |
| `scripts/run_phase2.py` | End-to-end Phase 2 runner |

**Input:** `data/processed/featured_games.parquet`

**Outputs:**
- `backend/models/nba_sentinel_pipeline.pkl`
- `backend/models/training_metrics.json`

**Run:**
```bash
python scripts/run_phase2.py
```

---

**Run:**
```bash
python scripts/run_phase2_5.py
```

**Results (test set 2023–2025 vs Phase 2 baseline):**
| Metric | Phase 2 | Phase 2.5 |
|--------|---------|-----------|
| MAE | 4.69 | **4.65** |
| RMSE | 6.12 | **6.04** |
| R² | 0.51 | **0.52** |

New signals: `days_rest`, `home`, `rolling_mp_3g`, `rolling_usage_3g`, `opp_def_roll_5`, team/opponent pace rolls.

---

## Phase 2.6 — External Web Data

**Goal:** Integrate Odds API, injury scraping, and `nba_api` defensive ratings. Train on rotation players (≥20 min rolling avg).

| Module | Source |
|--------|--------|
| `backend/pipeline/ingest/odds.py` | The Odds API (live lines; historical requires paid plan) |
| `backend/pipeline/ingest/injuries.py` | Basketball Reference injury report |
| `backend/pipeline/ingest/nba_defense.py` | `nba_api` team `DEF_RATING` by season |

**Setup:** copy `.env.example` → `.env` and set `ODDS_API_KEY`.

**Run:**
```bash
python scripts/run_phase2_6.py
```

**Results (rotation players, test 2023–2025):**
| Metric | Value |
|--------|-------|
| MAE | **5.32** pts (mean actual: 14.1 pts) |
| Within 5 pts | **55.5%** |
| Within 7 pts | **71.6%** |
| vs last-3-game baseline | **8.7% better** |

Note: absolute MAE is higher than Phase 2.5 because this targets rotation scorers (~14 pts/game), not all players (~10.5 pts). Odds API historical lines require a paid plan; training uses pace-based `game_total_ou` proxy until live odds are available.

---

## Phase 2.7 — Advanced Free Optimizations

**Goal:** Historical DNP availability, EWMA/multi-window form, starter/playoff signals, possessions/PIE, two-stage minutes×efficiency model, hyperparameter tuning.

**Run:**
```bash
python scripts/run_phase2_7.py
```

**Results (rotation players, test 2023–2025):**
| Metric | Phase 2.6 | Phase 2.7 |
|--------|-----------|-----------|
| MAE | 5.32 | **5.17** |
| R² | 0.405 | **0.432** |
| Within 5 pts | ~55.5% | **~57%** |

Model type: `predicted_MP × predicted_pts_per_min` (two-stage).

---

## Phase 2.8 — Memory-Safe Sidecars

**Goal:** Use betting CSVs, `TeamStatisticsExtended`, `Games.csv`, and `PlayByPlay.parquet` without rebuilding 200MB+ parquet files.

**Run:**
```bash
python scripts/run_phase2_8.py
python scripts/run_phase2_8.py --skip-pbp --skip-tune   # faster, lower RAM
```

**What it does:**
- Builds small tables in `data/processed/sidecars/` (~few MB each)
- Loads existing `featured_games.parquet` (no ETL rebuild)
- Joins sidecars at **train time only**

**New features:** historical `game_total_ou`, `spread_home`, `moneyline_home`, team extended pace/offense rolls, PBP blowout roll, attendance.

**Important:** Your betting CSVs cover **2006–2018 only** (~14,918 games). The test set is **2023–2025**, so odds do not improve held-out metrics yet — they will help when evaluating older seasons or if you add recent odds. Team-extended + PBP sidecars apply to all years.

| Metric (rotation test 2023–25) | Phase 2.7 | Phase 2.8 |
|--------------------------------|-----------|-----------|
| MAE | 5.17 | 5.17 |
| R² | 0.433 | 0.433 |

---

## Phase 3 — FastAPI

**Goal:** Serve player autocomplete and PTS predictions over HTTP.

| File | Role |
|------|------|
| `backend/app.py` | FastAPI routes + CORS |
| `backend/inference.py` | Prediction response builder |
| `scripts/run_api.py` | Uvicorn runner |

**Endpoints:**
- `GET /api/health` — readiness check
- `GET /api/players` — unique player names (optional `?q=` filter)
- `GET /api/predict?player={name}` — predicted PTS + confidence interval

**Run:**
```bash
pip install -r requirements.txt
python scripts/run_api.py
python scripts/run_api.py --reload   # dev auto-reload
```

Server defaults to `http://127.0.0.1:8000`. Interactive docs at `/docs`.

---

## Phase 4 — React Frontend

**Goal:** Dark-mode MLOps dashboard matching `frontend/UI_TEMPLATE.md`.

| File | Role |
|------|------|
| `frontend/src/App.jsx` | Bento grid layout |
| `frontend/src/components/PlayerSearch.jsx` | Autocomplete search |
| `frontend/src/components/PlayerProfile.jsx` | Player card + form metrics |
| `frontend/src/components/PredictionCard.jsx` | PTS prediction + confidence bar |
| `frontend/src/components/AnalyticsChart.jsx` | Recharts area + reference line |
| `frontend/src/components/PipelineMetrics.jsx` | Pipeline trace log |
| `frontend/src/components/Header.jsx` | Title + search |

**Run (API must be on port 8000):**
```bash
cd frontend
npm install
npm run dev
```

Dashboard: `http://127.0.0.1:5173` — Vite proxies `/api` → FastAPI.
