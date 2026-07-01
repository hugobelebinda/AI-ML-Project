"""Phase 2 — Two-stage training pipeline with hyperparameter tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.pipeline.config import (
    APM_TARGET_COLUMN,
    AST_TARGET_COLUMN,
    CATEGORICAL_FEATURES,
    FEATURED_GAMES_FILE,
    HPO_N_ITER,
    HPO_N_ITER_MINUTES,
    HPO_SAMPLE_SIZE,
    MIN_ROLLING_MP_FOR_TRAINING,
    MODEL_ARTIFACT_FILE,
    MODELS_DIR,
    MP_TARGET_COLUMN,
    NUMERIC_FEATURES,
    PLAYERS_FILE,
    PPM_TARGET_COLUMN,
    REB_TARGET_COLUMN,
    RPM_TARGET_COLUMN,
    RATE_TARGET_COLUMNS,
    STAT_TARGET_COLUMNS,
    TARGET_COLUMN,
    TRAIN_END_SEASON,
    TEST_END_SEASON,
    TEST_START_SEASON,
    TRAINING_METRICS_FILE,
)
from backend.pipeline.features import run_features
from backend.pipeline.sidecars import join_sidecar_features


@dataclass
class TrainingMetrics:
    train_rows: int
    test_rows: int
    train_end_season: int
    test_start_season: int
    test_end_season: int
    mae: float
    rmse: float
    r2: float
    residual_std: float
    mae_minutes: float
    mae_pts_per_min: float
    mae_ast: float | None = None
    mae_reb: float | None = None
    residual_std_ast: float | None = None
    residual_std_reb: float | None = None
    model_type: str = "two_stage_mp_multi"


def attach_player_age(df: pd.DataFrame) -> pd.DataFrame:
    players = pd.read_csv(PLAYERS_FILE, usecols=["personId", "birthDate"])
    players = players.rename(columns={"personId": "player_id"})
    players["birthDate"] = pd.to_datetime(players["birthDate"], errors="coerce")

    merged = df.merge(players, on="player_id", how="left")
    age_years = (merged["game_date"] - merged["birthDate"]).dt.days / 365.25
    merged["Age"] = age_years.round(1)
    return merged.drop(columns=["birthDate"])


def attach_stat_rate_features(df: pd.DataFrame) -> pd.DataFrame:
    """AST/REB rolling features and per-minute rates (no full parquet rebuild)."""
    if "AST" not in df.columns or "REB" not in df.columns:
        return df

    frame = df.sort_values(["player_id", "game_date", "game_id"]).copy()
    mp = frame["MP"].clip(lower=1.0)
    frame[APM_TARGET_COLUMN] = frame["AST"] / mp
    frame[RPM_TARGET_COLUMN] = frame["REB"] / mp

    grouped = frame.groupby("player_id", group_keys=False)
    if "rolling_ast_3g" not in frame.columns:
        frame["rolling_ast_3g"] = grouped["AST"].transform(
            lambda series: series.shift(1).rolling(3, min_periods=1).mean()
        )
        frame["rolling_reb_3g"] = grouped["REB"].transform(
            lambda series: series.shift(1).rolling(3, min_periods=1).mean()
        )
    return frame


def prepare_training_frame(featured_df: pd.DataFrame) -> pd.DataFrame:
    df = join_sidecar_features(featured_df)
    df = attach_player_age(df)
    df = attach_stat_rate_features(df)
    df = df.dropna(subset=[TARGET_COLUMN, AST_TARGET_COLUMN, REB_TARGET_COLUMN, MP_TARGET_COLUMN, "season", "Age"])
    df[PPM_TARGET_COLUMN] = df[TARGET_COLUMN] / df[MP_TARGET_COLUMN].clip(lower=1.0)

    if MIN_ROLLING_MP_FOR_TRAINING > 0 and "rolling_mp_3g" in df.columns:
        df = df.loc[df["rolling_mp_3g"] >= MIN_ROLLING_MP_FOR_TRAINING].copy()

    required_columns = (
        CATEGORICAL_FEATURES
        + NUMERIC_FEATURES
        + [
            TARGET_COLUMN,
            AST_TARGET_COLUMN,
            REB_TARGET_COLUMN,
            MP_TARGET_COLUMN,
            PPM_TARGET_COLUMN,
            APM_TARGET_COLUMN,
            RPM_TARGET_COLUMN,
            "season",
        ]
    )
    return df[required_columns + ["player_name", "game_date", "player_id"]].copy()


def chronological_split(
    df: pd.DataFrame,
    train_end_season: int = TRAIN_END_SEASON,
    test_start_season: int = TEST_START_SEASON,
    test_end_season: int = TEST_END_SEASON,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on seasons up to `train_end_season`; test on `test_start_season`–`test_end_season`."""
    train_df = df.loc[df["season"] <= train_end_season].copy()
    test_df = df.loc[
        (df["season"] >= test_start_season) & (df["season"] <= test_end_season)
    ].copy()
    return train_df, test_df


def build_model_pipeline(params: dict[str, Any] | None = None) -> Pipeline:
    regressor_kwargs = {
        "max_iter": 200,
        "learning_rate": 0.08,
        "max_depth": 10,
        "min_samples_leaf": 20,
        "random_state": 42,
    }
    if params:
        regressor_kwargs.update(params)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", HistGradientBoostingRegressor(**regressor_kwargs)),
        ]
    )


def tune_regressor_params(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    sample_size: int = HPO_SAMPLE_SIZE,
    n_iter: int = HPO_N_ITER,
) -> dict[str, Any]:
    """Randomized search on a chronological subsample of the training set."""
    if len(x_train) > sample_size:
        sample_idx = np.random.default_rng(42).choice(len(x_train), size=sample_size, replace=False)
        tune_frame = x_train.iloc[sample_idx]
        y_tune = y_train[sample_idx]
    else:
        tune_frame = x_train
        y_tune = y_train

    pipeline = build_model_pipeline()
    search = RandomizedSearchCV(
        pipeline,
        param_distributions={
            "regressor__max_depth": [6, 8, 10, 12],
            "regressor__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "regressor__min_samples_leaf": [10, 20, 40],
            "regressor__max_iter": [150, 200, 250],
        },
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=3,
        random_state=42,
        n_jobs=1,
    )
    search.fit(tune_frame, y_tune)
    best = search.best_params_
    return {
        "max_depth": best["regressor__max_depth"],
        "learning_rate": best["regressor__learning_rate"],
        "min_samples_leaf": best["regressor__min_samples_leaf"],
        "max_iter": best["regressor__max_iter"],
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "residual_std": float(np.std(residuals)),
    }


def get_feature_importances(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    max_samples: int = 3000,
) -> list[dict[str, float]]:
    from sklearn.inspection import permutation_importance

    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["categorical"]
    cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    feature_names = cat_names + NUMERIC_FEATURES

    if len(x_test) > max_samples:
        x_sample = x_test.sample(n=max_samples, random_state=42)
        y_sample = y_test.loc[x_sample.index].to_numpy()
    else:
        x_sample = x_test
        y_sample = y_test.to_numpy()

    result = permutation_importance(
        pipeline,
        x_sample,
        y_sample,
        n_repeats=2,
        random_state=42,
        n_jobs=1,
    )
    ranked = sorted(
        zip(feature_names, result.importances_mean),
        key=lambda item: item[1],
        reverse=True,
    )
    return [{"feature": name, "importance": float(score)} for name, score in ranked]


def train_model(
    featured_df: pd.DataFrame | None = None,
    train_end_season: int = TRAIN_END_SEASON,
    test_start_season: int = TEST_START_SEASON,
    test_end_season: int = TEST_END_SEASON,
    save: bool = True,
    tune_hyperparameters: bool = True,
) -> tuple[dict[str, Pipeline], TrainingMetrics, list[dict[str, float]]]:
    if featured_df is None:
        if FEATURED_GAMES_FILE.exists():
            featured_df = pd.read_parquet(FEATURED_GAMES_FILE)
        else:
            featured_df = run_features(save=True)

    training_df = prepare_training_frame(featured_df)
    train_df, test_df = chronological_split(
        training_df, train_end_season, test_start_season, test_end_season
    )

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Chronological split produced an empty train or test set. "
            f"Train rows: {len(train_df)}, test rows: {len(test_df)}"
        )

    feature_columns = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    x_train = train_df[feature_columns]
    y_mp_train = train_df[MP_TARGET_COLUMN].to_numpy()
    y_ppm_train = train_df[PPM_TARGET_COLUMN].to_numpy()
    y_apm_train = train_df[APM_TARGET_COLUMN].to_numpy()
    y_rpm_train = train_df[RPM_TARGET_COLUMN].to_numpy()
    x_test = test_df[feature_columns]
    y_pts_test = test_df[TARGET_COLUMN].to_numpy()
    y_ast_test = test_df[AST_TARGET_COLUMN].to_numpy()
    y_reb_test = test_df[REB_TARGET_COLUMN].to_numpy()

    minutes_params = (
        tune_regressor_params(
            x_train, y_mp_train, n_iter=HPO_N_ITER_MINUTES
        )
        if tune_hyperparameters
        else None
    )
    ppm_params = tune_regressor_params(x_train, y_ppm_train) if tune_hyperparameters else None
    rate_params = ppm_params

    minutes_pipeline = build_model_pipeline(minutes_params)
    ppm_pipeline = build_model_pipeline(ppm_params)
    apm_pipeline = build_model_pipeline(rate_params)
    rpm_pipeline = build_model_pipeline(rate_params)

    minutes_pipeline.fit(x_train, y_mp_train)
    ppm_pipeline.fit(x_train, y_ppm_train)
    apm_pipeline.fit(x_train, y_apm_train)
    rpm_pipeline.fit(x_train, y_rpm_train)

    pred_mp = minutes_pipeline.predict(x_test)
    pred_ppm = ppm_pipeline.predict(x_test)
    pred_apm = apm_pipeline.predict(x_test)
    pred_rpm = rpm_pipeline.predict(x_test)
    pred_mp_clip = np.clip(pred_mp, 0, None)
    pred_pts = pred_mp_clip * np.clip(pred_ppm, 0, None)
    pred_ast = pred_mp_clip * np.clip(pred_apm, 0, None)
    pred_reb = pred_mp_clip * np.clip(pred_rpm, 0, None)

    scores = evaluate_predictions(y_pts_test, pred_pts)
    ast_scores = evaluate_predictions(y_ast_test, pred_ast)
    reb_scores = evaluate_predictions(y_reb_test, pred_reb)

    metrics = TrainingMetrics(
        train_rows=len(train_df),
        test_rows=len(test_df),
        train_end_season=train_end_season,
        test_start_season=test_start_season,
        test_end_season=test_end_season,
        mae_minutes=float(mean_absolute_error(test_df[MP_TARGET_COLUMN], pred_mp)),
        mae_pts_per_min=float(mean_absolute_error(test_df[PPM_TARGET_COLUMN], pred_ppm)),
        mae_ast=ast_scores["mae"],
        mae_reb=reb_scores["mae"],
        residual_std_ast=ast_scores["residual_std"],
        residual_std_reb=reb_scores["residual_std"],
        **scores,
    )
    feature_importances = get_feature_importances(
        minutes_pipeline, x_test, test_df[MP_TARGET_COLUMN]
    )

    pipelines = {
        "minutes": minutes_pipeline,
        "ppm": ppm_pipeline,
        "apm": apm_pipeline,
        "rpm": rpm_pipeline,
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model_type": "two_stage_mp_multi",
            "minutes_pipeline": minutes_pipeline,
            "ppm_pipeline": ppm_pipeline,
            "apm_pipeline": apm_pipeline,
            "rpm_pipeline": rpm_pipeline,
            "pipelines": pipelines,
            "targets": STAT_TARGET_COLUMNS,
            "rate_targets": RATE_TARGET_COLUMNS,
            "target": TARGET_COLUMN,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "train_end_season": train_end_season,
            "test_start_season": test_start_season,
            "test_end_season": test_end_season,
            "tuned_params": {
                "minutes": minutes_params,
                "ppm": ppm_params,
                "apm": rate_params,
                "rpm": rate_params,
            },
            "metrics": asdict(metrics),
            "feature_importances": feature_importances,
        }
        joblib.dump(artifact, MODEL_ARTIFACT_FILE)

        TRAINING_METRICS_FILE.write_text(
            json.dumps(
                {
                    **asdict(metrics),
                    "top_features": feature_importances[:10],
                    "tuned_params": {
                        "minutes": minutes_params,
                        "ppm": ppm_params,
                        "apm": rate_params,
                        "rpm": rate_params,
                    },
                },
                indent=2,
            )
        )

    return pipelines, metrics, feature_importances


def predict_player_stats(artifact: dict[str, Any], features: pd.DataFrame) -> dict[str, float]:
    """Predict PTS, AST, and REB for one or more feature rows."""
    pred_mp = np.clip(artifact["minutes_pipeline"].predict(features), 0, None)
    pred_ppm = np.clip(artifact["ppm_pipeline"].predict(features), 0, None)
    pred_pts = pred_mp * pred_ppm

    result = {"pts": float(pred_pts[0]) if len(pred_pts) == 1 else pred_pts}
    if "apm_pipeline" in artifact:
        pred_apm = np.clip(artifact["apm_pipeline"].predict(features), 0, None)
        pred_ast = pred_mp * pred_apm
        result["ast"] = float(pred_ast[0]) if len(pred_ast) == 1 else pred_ast
    if "rpm_pipeline" in artifact:
        pred_rpm = np.clip(artifact["rpm_pipeline"].predict(features), 0, None)
        pred_reb = pred_mp * pred_rpm
        result["reb"] = float(pred_reb[0]) if len(pred_reb) == 1 else pred_reb
    return result


def predict_points(artifact: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    stats = predict_player_stats(artifact, features)
    pts = stats["pts"]
    return np.array([pts]) if isinstance(pts, float) else np.asarray(pts)


def prepare_inference_features(
    player_name: str,
    featured_df: pd.DataFrame | None = None,
    refresh_injuries: bool = True,
    refresh_odds: bool = True,
) -> pd.DataFrame:
    """
  Build a single-row feature frame for live prediction.

  Joins sidecars, optionally refreshes injury + odds caches, and attaches age.
    """
    from backend.pipeline.ingest.injuries import (
        attach_injury_flags,
        fetch_current_injuries,
        load_cached_injuries,
    )
    from backend.pipeline.ingest.odds import (
        build_player_game_odds_lookup,
        fetch_and_cache_odds,
        load_cached_odds,
    )

    if featured_df is None:
        if not FEATURED_GAMES_FILE.exists():
            raise FileNotFoundError(f"Missing featured games: {FEATURED_GAMES_FILE}")
        featured_df = pd.read_parquet(FEATURED_GAMES_FILE)

    player_rows = featured_df.loc[featured_df["player_name"] == player_name]
    if player_rows.empty:
        raise ValueError(f"Player not found: {player_name}")

    player_rows = attach_stat_rate_features(player_rows)
    latest = player_rows.sort_values("game_date").iloc[[-1]].copy()
    latest = join_sidecar_features(latest)

    if refresh_injuries:
        try:
            injuries = fetch_current_injuries(save=True)
        except Exception:
            injuries = load_cached_injuries()
        latest = attach_injury_flags(latest, injuries)
    else:
        latest = attach_injury_flags(latest)

    if refresh_odds:
        try:
            odds_df = fetch_and_cache_odds(save=True, append_history=True)
        except (ValueError, Exception):
            odds_df = load_cached_odds()
        if not odds_df.empty:
            latest = build_player_game_odds_lookup(latest, odds_df)

    latest = attach_player_age(latest)
    for col in ("rolling_ast_3g", "rolling_reb_3g"):
        if col in latest.columns:
            latest[col] = latest[col].fillna(0.0)
    feature_columns = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    return latest[feature_columns].copy()


def predict_player_points(
    player_name: str,
    artifact: dict[str, Any] | None = None,
    featured_df: pd.DataFrame | None = None,
    refresh_injuries: bool = True,
    refresh_odds: bool = True,
) -> float:
    """End-to-end inference helper for Phase 3 and scripts."""
    model = artifact or load_model_artifact()
    features = prepare_inference_features(
        player_name,
        featured_df=featured_df,
        refresh_injuries=refresh_injuries,
        refresh_odds=refresh_odds,
    )
    return float(predict_points(model, features)[0])


def load_model_artifact(model_path: Path | None = None) -> dict[str, Any]:
    path = model_path or MODEL_ARTIFACT_FILE
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


if __name__ == "__main__":
    _, training_metrics, top_features = train_model()
    print(f"Train rows (season <= {training_metrics.train_end_season}): {training_metrics.train_rows:,}")
    print(
        f"Test rows  (season {training_metrics.test_start_season}"
        f"-{training_metrics.test_end_season}): {training_metrics.test_rows:,}"
    )
    print(f"MAE:  {training_metrics.mae:.3f}")
    print(f"RMSE: {training_metrics.rmse:.3f}")
    print(f"R2:   {training_metrics.r2:.3f}")
    print(f"Minutes MAE: {training_metrics.mae_minutes:.2f}")
    print(f"PPM MAE:     {training_metrics.mae_pts_per_min:.3f}")
    if training_metrics.mae_ast is not None:
        print(f"AST MAE:     {training_metrics.mae_ast:.3f}")
    if training_metrics.mae_reb is not None:
        print(f"REB MAE:     {training_metrics.mae_reb:.3f}")
    print("\nTop features:")
    for item in top_features[:5]:
        print(f"  {item['feature']}: {item['importance']:.4f}")
