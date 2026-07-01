from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"

PLAYER_STATS_FILE = RAW_DATA_DIR / "PlayerStatistics.csv"
PLAYER_STATS_EXTENDED_FILE = RAW_DATA_DIR / "PlayerStatisticsExtended.csv"
TEAM_STATS_FILE = RAW_DATA_DIR / "TeamStatistics.csv"
GAMES_FILE = RAW_DATA_DIR / "Games.csv"

CLEANED_GAMES_FILE = PROCESSED_DATA_DIR / "cleaned_games.parquet"
FEATURED_GAMES_FILE = PROCESSED_DATA_DIR / "featured_games.parquet"
SEASON_SUMMARY_FILE = PROCESSED_DATA_DIR / "season_summary.parquet"
TEAM_ROLLING_FILE = PROCESSED_DATA_DIR / "team_rolling.parquet"
TEAM_DEFENSE_FILE = PROCESSED_DATA_DIR / "team_defense_ratings.parquet"
AVAILABILITY_FILE = PROCESSED_DATA_DIR / "availability_calendar.parquet"
ODDS_CACHE_FILE = RAW_DATA_DIR / "odds" / "odds_cache.json"
ODDS_HISTORY_FILE = RAW_DATA_DIR / "odds" / "odds_history.parquet"
INJURIES_CACHE_FILE = RAW_DATA_DIR / "injuries" / "current_injuries.parquet"
SIDECAR_DIR = PROCESSED_DATA_DIR / "sidecars"
PLAYBYPLAY_FILE = RAW_DATA_DIR / "PlayByPlay.parquet"
BETTING_TOTALS_FILE = RAW_DATA_DIR / "odds" / "historical" / "nba_betting_totals.csv"
BETTING_SPREAD_FILE = RAW_DATA_DIR / "odds" / "historical" / "nba_betting_spread.csv"
BETTING_MONEYLINE_FILE = RAW_DATA_DIR / "odds" / "historical" / "nba_betting_money_line.csv"
TEAM_STATS_EXTENDED_FILE = RAW_DATA_DIR / "TeamStatisticsExtended.csv"
PLAYERS_FILE = RAW_DATA_DIR / "Players.csv"

MIN_SEASON_GAMES = 5
MIN_ROLLING_MP_FOR_TRAINING = 20

TRAIN_END_SEASON = 2022
TEST_START_SEASON = 2023
TEST_END_SEASON = 2025
MODEL_ARTIFACT_FILE = MODELS_DIR / "nba_sentinel_pipeline.pkl"
TRAINING_METRICS_FILE = MODELS_DIR / "training_metrics.json"

EXTENDED_STAT_COLUMNS = [
    "usagePercentage",
    "estimatedUsagePercentage",
    "estimatedPace",
    "offensiveRating",
    "defensiveRating",
    "trueShootingPercentage",
    "possessions",
    "playerImpactEstimate",
    "assistPercentage",
]

EXTENDED_COLUMN_MAP = {
    "usagePercentage": "usage_pct",
    "estimatedUsagePercentage": "usage_pct_est",
    "estimatedPace": "pace",
    "offensiveRating": "off_rating",
    "defensiveRating": "def_rating",
    "trueShootingPercentage": "ts_pct_ext",
    "possessions": "possessions",
    "playerImpactEstimate": "pie",
    "assistPercentage": "ast_pct",
}

ROLLING_WINDOWS = [3, 5, 10]
EWMA_SPAN = 5

CATEGORICAL_FEATURES = ["Pos"]
NUMERIC_FEATURES = [
    "Age",
    "home",
    "is_playoff",
    "is_starter",
    "started_last_game",
    "starter_rate_5g",
    "days_rest",
    "games_in_last_7_days",
    "is_back_to_back",
    "rolling_mp_3g",
    "rolling_mp_5g",
    "rolling_mp_10g",
    "ewma_mp_5g",
    "rolling_pts_3g",
    "rolling_ast_3g",
    "rolling_reb_3g",
    "rolling_pts_5g",
    "rolling_pts_10g",
    "ewma_pts_5g",
    "rolling_pts_home_5g",
    "rolling_pts_away_5g",
    "pts_volatility_5g",
    "rolling_ts_3g",
    "rolling_usage_3g",
    "rolling_possessions_5g",
    "rolling_pie_5g",
    "rolling_pace_3g",
    "form_lag_pts",
    "form_lag_ts",
    "form_lag_safety",
    "career_baseline_pts",
    "career_baseline_ts",
    "opp_def_roll_5",
    "opp_pace_roll_5",
    "team_pace_roll_5",
    "opp_def_rating_season",
    "game_total_ou",
    "spread_home",
    "moneyline_home",
    "team_ext_pace_roll",
    "team_ext_off_roll",
    "opp_ext_pace_roll",
    "opp_ext_off_roll",
    "team_pbp_blowout_roll",
    "teammates_out_usage",
    "rolling_pts_vs_opp_5g",
    "attendance",
    "games_missed_last_14d",
    "availability_rate_10g",
    "returning_from_absence",
    "injury_risk_flag",
    "injury_status_code",
]

TARGET_COLUMN = "PTS"
AST_TARGET_COLUMN = "AST"
REB_TARGET_COLUMN = "REB"
MP_TARGET_COLUMN = "MP"
PPM_TARGET_COLUMN = "pts_per_min"
APM_TARGET_COLUMN = "ast_per_min"
RPM_TARGET_COLUMN = "reb_per_min"

RATE_TARGET_COLUMNS = {
    "pts": PPM_TARGET_COLUMN,
    "ast": APM_TARGET_COLUMN,
    "reb": RPM_TARGET_COLUMN,
}
STAT_TARGET_COLUMNS = {
    "pts": TARGET_COLUMN,
    "ast": AST_TARGET_COLUMN,
    "reb": REB_TARGET_COLUMN,
}

TEAM_ROLLING_WINDOW = 5
HPO_SAMPLE_SIZE = 80_000
HPO_N_ITER = 12
HPO_N_ITER_MINUTES = 16

HIGH_USAGE_THRESHOLD = 0.20
