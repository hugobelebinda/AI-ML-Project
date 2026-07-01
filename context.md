# NBA Performance Sentinel — Agent Handoff Context

> **Read this first.** This document captures the full project state as of Phase 2.8 completion. The user validates each phase before moving on. **Next work: Phase 3 (FastAPI) → Phase 4 (React frontend).**

---

## 1. Project summary

**Name:** NBA Performance Sentinel

**Goal:** End-to-end web dashboard that predicts a player's **points (PTS)** for an upcoming game using historical NBA data, engineered features, and a scikit-learn model served via FastAPI to a React + Tailwind + Recharts UI.

**GitHub:** https://github.com/hugobelebinda/AI-ML-Project

**User preference:** Build incrementally by phase; user validates before next phase. Avoid freezing the user's machine (see §9).

---

## 2. Original blueprint (user spec)

### Backend pipeline
| Component | Spec | Status |
|-----------|------|--------|
| `backend/pipeline/etl.py` | Pandas cleaning: trade/TOT aggregation, minutes parsing, min 5 games/season filter | ✅ Done (adapted for game-level Kaggle data) |
| `backend/pipeline/features.py` | TS%, safety index, form-lag rolling windows | ✅ Done + extended heavily |
| `backend/pipeline/train.py` | ColumnTransformer, HistGradientBoosting, chronological split ≤2022, `.pkl` | ✅ Done (two-stage model) |
| `backend/app.py` | `GET /api/players`, `GET /api/predict?player={name}` | ❌ Not started (Phase 3) |

### Frontend (Phase 4)
- `PlayerSearch.jsx` — autocomplete from `/api/players`
- `PredictionCard.jsx` — predicted PTS, TS%, loading skeletons
- `AnalyticsChart.jsx` — Recharts historical scoring vs prediction line

---

## 3. Repository layout

```
AI-ML Project/
├── context.md                 # THIS FILE — agent handoff
├── PHASES.md                  # Phase roadmap + metrics history
├── README.md
├── requirements.txt
├── .env                       # ODDS_API_KEY (gitignored) — DO NOT COMMIT
├── .env.example
├── backend/
│   ├── models/
│   │   ├── nba_sentinel_pipeline.pkl   # Serialized model artifact
│   │   └── training_metrics.json
│   └── pipeline/
│       ├── config.py          # Paths, feature lists, constants
│       ├── etl.py             # Phase 1a: load, clean, enrich hook
│       ├── enrich.py          # Merge extended CSVs + team context + odds proxy
│       ├── features.py        # Phase 1b: sabermetrics + advanced features
│       ├── availability.py    # DNP calendar from raw logs
│       ├── sidecars.py        # Phase 2.8: small join tables (memory-safe)
│       ├── train.py           # Two-stage model + HPO + predict_points()
│       └── ingest/
│           ├── odds.py        # The Odds API (live lines only on free tier)
│           ├── injuries.py    # Scrape Basketball Reference injury report
│           ├── nba_defense.py # nba_api team DEF_RATING by season
│           └── team_names.py  # Short name ↔ full name mapping
├── data/
│   ├── raw/                   # Source CSVs (gitignored via data/)
│   │   ├── PlayerStatistics.csv          (~372 MB)
│   │   ├── PlayerStatisticsExtended.csv  (~433 MB)
│   │   ├── TeamStatistics.csv            (~35 MB)
│   │   ├── TeamStatisticsExtended.csv    (~37 MB)
│   │   ├── Games.csv                       (~11 MB)
│   │   ├── Players.csv
│   │   ├── TeamHistories.csv
│   │   ├── PlayByPlay.parquet              (~890 MB, 18.7M rows)
│   │   └── odds/
│   │       ├── historical/
│   │       │   ├── nba_betting_totals.csv
│   │       │   ├── nba_betting_spread.csv
│   │       │   └── nba_betting_money_line.csv
│   │       ├── odds_cache.json             # Live Odds API cache
│   │       └── current_odds.parquet
│   └── processed/             # gitignored
│       ├── cleaned_games.parquet           (~46 MB)
│       ├── featured_games.parquet          (~211 MB) — main feature matrix
│       ├── season_summary.parquet
│       ├── team_rolling.parquet
│       ├── team_defense_ratings.parquet
│       ├── availability_calendar.parquet   (~4.3 MB)
│       └── sidecars/                       # Phase 2.8 small joins
│           ├── game_odds_totals.parquet
│           ├── game_odds_team.parquet
│           ├── team_ext_rolling.parquet
│           ├── game_pbp_summary.parquet
│           ├── team_pbp_rolling.parquet
│           └── games_context.parquet
└── scripts/
    ├── run_phase1.py
    ├── run_phase2.py
    ├── run_phase2_5.py
    ├── run_phase2_6.py
    ├── run_phase2_7.py      # Full rebuild (heavy — can freeze machine)
    └── run_phase2_8.py      # Memory-safe retrain (PREFERRED for odds/sidecars)
```

---

## 4. Data source

**Kaggle dataset:** [Historical NBA Data & Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) (eoinamoore)

**Granularity:** **Game-level** (one row per player per game), NOT season-aggregated Basketball Reference style. The ETL still implements season-level TOT aggregation for traded players via `aggregate_traded_player_seasons()`.

**Key column mappings** (`etl.py` `COLUMN_MAP`):
| Raw (Kaggle) | Internal |
|--------------|----------|
| `personId` | `player_id` |
| `gameId` | `game_id` |
| `points` | `PTS` |
| `numMinutes` | `MP` |
| `playerteamName` | `Tm` |
| `startingPosition` | `Pos` |
| `gameDate` | `game_date` |
| `gameType` | `game_type` |

**NBA season derivation:** Oct–Jun; season label = year if month ≥ 10 else year − 1.

**Betting CSVs:** Join on `game_id` (int). **Coverage: 2006–2018** (~14,918 games). Test season **2018** now overlaps with betting data; 2019–2021 use pace proxy for odds columns.

---

## 5. Pipeline architecture (execution order)

```
PlayerStatistics.csv + Players.csv
        │
        ▼
   etl.py ──► clean (DNP drop, minutes, min 5 games/season)
        │
        ▼
  enrich.py ──► PlayerStatisticsExtended merge
        │       TeamStatistics rolling defense/pace
        │       nba_api season DEF_RATING (opponent)
        │       Odds API live cache OR pace proxy for game_total_ou
        │
        ▼
 cleaned_games.parquet
        │
        ▼
 features.py ──► TS%, safety index, schedule, form-lag, EWMA,
        │         starter flags, playoff, availability, injuries
        │
        ▼
 featured_games.parquet  (1,389,538 rows — DO NOT REBUILD casually)
        │
        ▼
 sidecars.py (Phase 2.8) ──► join at TRAIN TIME via join_sidecar_features()
        │
        ▼
 train.py ──► prepare_training_frame() → two-stage fit → .pkl
```

### Module responsibilities

| Module | Purpose |
|--------|---------|
| `etl.py` | Load raw, `is_starter` flag, DNP filter, parse minutes, season filter, call `enrich_player_games()` |
| `enrich.py` | Extended player stats, team rolling, nba defense, live odds / pace proxy |
| `features.py` | All player-level engineered features (see §6) |
| `availability.py` | Scan full raw CSV for DNP rows → `games_missed_last_14d`, `availability_rate_10g` |
| `sidecars.py` | Build small game/team tables; `join_sidecar_features()` for memory-safe joins |
| `train.py` | Age attach, rotation filter, sidecar join, two-stage training, `predict_points()` |
| `ingest/*` | External web data fetchers (odds, injuries, nba_api) |

---

## 6. Feature engineering details

### Pre-game only (no same-game leakage)
All rolling/EWMA features use `.shift(1)` so the current game is excluded.

### Core sabermetrics (`features.py`)
- **TS%:** `PTS / (2 * (FGA + 0.44 * FTA))`
- **Safety index:** `AST / TOV` (0 if TOV = 0)
- **Form-lag:** rolling 3g mean − career expanding mean (PTS, TS%, safety)

### Schedule / context
- `days_rest`, `is_back_to_back`, `home`, `games_in_last_7_days`
- `is_playoff` (from `game_type` containing "Playoff")
- `is_starter`, `starter_rate_5g` (from raw `startingPosition` before roster fill)

### Rolling windows
- Windows: **3, 5, 10** games for PTS, MP, usage, pace, possessions, PIE, TS%
- **EWMA** span 5 for PTS and MP
- Home/away PTS splits (`rolling_pts_home_5g`, `rolling_pts_away_5g`)
- `pts_volatility_5g` (std of last 5 PTS)

### Team / opponent context (`enrich.py` + `sidecars.py`)
- `opp_def_roll_5`, `opp_pace_roll_5`, `team_pace_roll_5` (from TeamStatistics)
- `opp_def_rating_season` (nba_api)
- `game_total_ou`, `spread_home`, `moneyline_home` (historical betting or pace proxy)
- `team_ext_pace_roll`, `team_ext_off_roll`, `opp_ext_*` (TeamStatisticsExtended)
- `team_pbp_blowout_roll` (PlayByPlay max score diff, lagged per team)
- `attendance` (Games.csv)

### Availability / injuries
- `games_missed_last_14d`, `availability_rate_10g` (from raw DNP calendar)
- `returning_from_absence` (days_rest ≥ 7), `injury_risk_flag` (≥ 10)
- `injury_status_code` (scraped injuries, last 30 days only)

### Full feature list
See `config.py` → `NUMERIC_FEATURES` (47 numeric) + `CATEGORICAL_FEATURES = ["Pos"]`.

**Note:** `Tm` (team one-hot) was **removed** in Phase 2.5 — it caused spurious permutation importance (e.g. `Tm_76ers`).

---

## 7. Model architecture (Phase 2.7+)

### Two-stage prediction
```
predicted_PTS = predicted_MP × predicted_pts_per_min
```

| Stage | Target | Pipeline |
|-------|--------|----------|
| 1 | `MP` (minutes) | `minutes_pipeline` |
| 2 | `pts_per_min` = PTS / MP | `ppm_pipeline` |

Both use identical preprocessing:
- `ColumnTransformer`: `OneHotEncoder(Pos)` + `StandardScaler(numeric)`
- `HistGradientBoostingRegressor` (tuned params in artifact)

### Training filters
- **Chronological split:** train `season ≤ 2017`, test **`season 2018–2021`** (`TRAIN_END_SEASON`, `TEST_START_SEASON`, `TEST_END_SEASON` in `config.py`)
- **Rotation filter:** `rolling_mp_3g >= 20` (`MIN_ROLLING_MP_FOR_TRAINING`)
- **Hyperparameter tuning:** RandomizedSearchCV on 80k subsample, 12 iterations (can skip with `--skip-tune`)

### Artifact structure (`nba_sentinel_pipeline.pkl`)
```python
{
    "model_type": "two_stage_mp_ppm",
    "minutes_pipeline": Pipeline,
    "ppm_pipeline": Pipeline,
    "pipelines": {"minutes": ..., "ppm": ...},
    "target": "PTS",
    "categorical_features": [...],
    "numeric_features": [...],
    "train_end_season": 2017,
    "test_start_season": 2018,
    "test_end_season": 2021,
    "tuned_params": {...},
    "metrics": {...},
    "feature_importances": [...],
}
```

### Inference helper
```python
from backend.pipeline.train import load_model_artifact, predict_points
artifact = load_model_artifact()
pred_pts = predict_points(artifact, feature_df[CATEGORICAL + NUMERIC])
```

---

## 8. Current model performance (Phase 2.8)

**Evaluation cohort:** Rotation players (≥20 min rolling avg), test seasons **2018–2021** (train ≤ 2017).

| Metric | Value |
|--------|-------|
| Train rows | 720,819 |
| Test rows | 66,682 |
| **MAE (PTS)** | **5.10** |
| RMSE | 6.53 |
| R² | 0.430 |
| MAE (minutes) | 4.52 |

**Why this split:** Aligns test window with historical betting CSV coverage (2006–2018) and pre-COVID/post-COVID mix in 2019–2021.

**Top features (minutes stage):** `rolling_mp_3g`, `Age`, `home`, `is_playoff`, `is_back_to_back`

### Metrics evolution (context)
| Phase | Cohort | MAE | Notes |
|-------|--------|-----|-------|
| 2 | All players | 4.69 | Single-stage, basic features |
| 2.5 | All players | 4.65 | + extended CSVs |
| 2.6 | Rotation | 5.32 | + web data; higher MAE because harder cohort |
| 2.7 | Rotation | 5.17 | Two-stage + EWMA + DNP |
| 2.8 | Rotation | 5.17 | + sidecars; no test improvement (betting 2006–18 only) |

---

## 9. Memory / performance warnings (CRITICAL)

**User's machine froze twice** when the agent re-ran full ETL + feature rebuild + large parquet writes.

### Heavy operations (avoid unless necessary)
| Operation | Approx cost |
|-----------|-------------|
| Full `run_etl()` | Reads 372 + 433 MB CSVs |
| `build_availability_calendar()` | Scans full PlayerStatistics |
| `run_features()` + save | Writes 211 MB featured parquet |
| `run_phase2_7.py` | Does ALL of the above |
| `build_playbyplay_summary()` | Reads 890 MB parquet in chunks (~30–60s, OK if chunked) |

### Safe workflow (preferred)
```bash
python scripts/run_phase2_8.py              # sidecars + retrain only
python scripts/run_phase2_8.py --skip-pbp --skip-tune   # fastest
```

**Rules for next agent:**
1. **Do NOT** rebuild `featured_games.parquet` unless features.py logic changed.
2. **Do NOT** re-run full ETL unless etl.py/enrich.py logic changed.
3. Use `sidecars.py` + `join_sidecar_features()` at train/inference time for new game-level data.
4. Process PlayByPlay in **row-group chunks** only (see `sidecars.py`).
5. Add `--skip-*` flags to any new runner scripts.

---

## 10. External integrations

### The Odds API
- Key in `.env`: `ODDS_API_KEY=...` (user provided; **never commit**)
- Free tier: live odds only; **historical odds return 401** (paid plan required)
- Offseason: 0 upcoming games returned
- Live fetch: `backend/pipeline/ingest/odds.py` → `data/raw/odds/`

### Basketball Reference injuries
- URL: https://www.basketball-reference.com/friv/injuries.fcgi
- Scraper: `ingest/injuries.py` → `data/raw/injuries/current_injuries.parquet`
- Only applied to games in **last 30 days** (avoid historical leakage)

### nba_api
- Package: `nba_api` (no key needed)
- Used for season-level `DEF_RATING` per team → `team_defense_ratings.parquet`
- Rate limit: `time.sleep(0.6)` between season requests

---

## 11. Phase 3 requirements (NOT STARTED)

Build `backend/app.py` with FastAPI:

### `GET /api/players`
- Return unique player names for autocomplete
- Source: `featured_games.parquet` or `cleaned_games.parquet` → `player_name` column

### `GET /api/predict?player={name}`
- Load `nba_sentinel_pipeline.pkl`
- Find player's **most recent row** in featured data (latest `game_date`)
- Build feature vector from lag features (already computed in last row)
- Call `predict_points(artifact, features)`
- Return JSON:
```json
{
  "player": "LeBron James",
  "predicted_pts": 24.8,
  "confidence_interval": {"low": 18.2, "high": 31.4},
  "true_shooting_pct": 0.587,
  "feature_impacts": [{"feature": "rolling_mp_3g", "impact": 0.42}],
  "historical_scoring": [{"date": "2024-03-15", "pts": 22}]
}
```
- Confidence interval: use `residual_std` from metrics → ±1.96σ
- Feature impacts: from artifact `feature_importances` or permutation
- Handle 404 if player not found
- Enable CORS for React frontend

### Phase 3 should also:
- Use `join_sidecar_features()` when building prediction row
- Optionally refresh injuries/odds on startup or via cron
- Add `uvicorn` to requirements.txt

---

## 12. Phase 4 requirements (NOT STARTED)

React + Tailwind + Recharts dashboard (dark theme, enterprise sports analytics look):

| Component | Behavior |
|-----------|----------|
| `PlayerSearch.jsx` | Controlled input, autocomplete from `/api/players`, triggers predict on select |
| `PredictionCard.jsx` | Predicted PTS, TS%, bento-grid layout, loading skeletons |
| `AnalyticsChart.jsx` | AreaChart/LineChart: historical game-by-game PTS + horizontal prediction threshold |

No frontend folder exists yet.

---

## 13. Environment setup

```bash
cd "/home/hugobele/Documents/Personal Project/AI-ML Project"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add ODDS_API_KEY if using live odds
```

### requirements.txt
```
pandas>=2.0
numpy>=1.24
pyarrow>=14.0
scikit-learn>=1.4
joblib>=1.3
requests>=2.31
beautifulsoup4>=4.12
lxml>=5.0
nba_api>=1.4
python-dotenv>=1.0
```
(Add `fastapi`, `uvicorn` in Phase 3)

---

## 14. Git / secrets

- Repo: https://github.com/hugobelebinda/AI-ML-Project
- `.gitignore` ignores: `data/`, `*.csv`, `*.parquet`, `*.pkl`, `.env`, `.venv`
- **Never commit** `.env` or API keys
- User asked agent not to commit unless explicitly requested

---

## 15. Known issues & gotchas

1. **Betting CSV date gap:** Historical odds 2006–2018; test includes 2018 (partial odds coverage) plus 2019–2021 without historical lines.
2. **Extended stats gap:** PlayerStatisticsExtended only from **1996+**; older games filled with 0.
3. **HistGradientBoosting** has no `feature_importances_` → use `permutation_importance` on 3k sample.
4. **HistGradientBoosting** needs `OneHotEncoder(sparse_output=False)` (dense matrices).
5. **`etl.py` had a syntax bug once** (`COLUMN_MAP` missing declaration) — fixed in Phase 1 recovery.
6. **Absolute MAE looks worse after rotation filter** — expected; cohort scores ~14 pts/game vs ~10.5 for all players.
7. **`prepare_training_frame()`** drops columns not in feature list; sidecar joins must happen inside it (already wired).
8. **PlayByPlay `gameId`** is string in parquet; cast to int for joins.

---

## 16. Quick command reference

| Task | Command |
|------|---------|
| Phase 1 only | `python scripts/run_phase1.py` |
| Latest safe retrain | `python scripts/run_phase2_8.py` |
| Fast retrain | `python scripts/run_phase2_8.py --skip-pbp --skip-tune` |
| Full rebuild (heavy) | `python scripts/run_phase2_7.py` |
| Train from Python | `from backend.pipeline.train import train_model` |

---

## 17. Suggested next steps for agent

1. **Phase 3:** Implement `backend/app.py` + `scripts/run_api.py` using `predict_points()`, `load_model_artifact()`, `join_sidecar_features()`.
2. **Phase 4:** Scaffold React app (Vite), proxy to FastAPI, build three components per spec.
3. **Optional accuracy work:** User needs betting data through 2023+ OR in-season Odds API caching; game-day lineups via `nba_api`.
4. **Do not** run `run_phase2_7.py` unless feature engineering code changed.

---

## 18. User communication preferences

- Phased delivery; wait for validation between phases
- Explain accuracy honestly (MAE, within-N-pts, baseline comparison)
- Memory-safe operations — user experienced freezes
- Do not commit/push unless asked
- Markdown links for URLs/paths

---

*Last updated: after Phase 2.8 completion. Model artifact reflects two-stage MP×PPM regressor with sidecar joins at train time.*
