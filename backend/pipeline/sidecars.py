"""Build small game-level sidecar tables for memory-safe feature joins."""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from backend.pipeline.config import (
    BETTING_MONEYLINE_FILE,
    BETTING_SPREAD_FILE,
    BETTING_TOTALS_FILE,
    CLEANED_GAMES_FILE,
    GAMES_FILE,
    HIGH_USAGE_THRESHOLD,
    ODDS_HISTORY_FILE,
    PLAYER_STATS_FILE,
    PLAYBYPLAY_FILE,
    SIDECAR_DIR,
    TEAM_STATS_EXTENDED_FILE,
    TEAM_STATS_FILE,
)

GAME_ODDS_TOTALS_FILE = SIDECAR_DIR / "game_odds_totals.parquet"
GAME_ODDS_TEAM_FILE = SIDECAR_DIR / "game_odds_team.parquet"
TEAM_EXT_ROLLING_FILE = SIDECAR_DIR / "team_ext_rolling.parquet"
GAME_PBP_FILE = SIDECAR_DIR / "game_pbp_summary.parquet"
TEAM_PBP_ROLLING_FILE = SIDECAR_DIR / "team_pbp_rolling.parquet"
GAMES_CONTEXT_FILE = SIDECAR_DIR / "games_context.parquet"
PLAYER_AVAILABILITY_FILE = SIDECAR_DIR / "player_availability.parquet"
TEAMMATE_ABSENCE_FILE = SIDECAR_DIR / "teammate_absence.parquet"
PLAYER_OPP_MATCHUP_FILE = SIDECAR_DIR / "player_opp_matchup.parquet"


def _ensure_sidecar_dir() -> None:
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)


def build_historical_odds_sidecar(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consensus pre-game totals, spreads, and moneylines per game/team."""
    totals = pd.read_csv(BETTING_TOTALS_FILE, usecols=["game_id", "total1"])
    spreads = pd.read_csv(BETTING_SPREAD_FILE, usecols=["game_id", "team_id", "spread1"])
    moneylines = pd.read_csv(
        BETTING_MONEYLINE_FILE, usecols=["game_id", "team_id", "price1"]
    )

    game_totals = totals.groupby("game_id", as_index=False).agg(
        game_total_ou_hist=("total1", "mean")
    )
    game_totals["game_id"] = game_totals["game_id"].astype(int)

    team_spreads = spreads.groupby(["game_id", "team_id"], as_index=False).agg(
        spread_team=("spread1", "mean")
    )
    team_ml = moneylines.groupby(["game_id", "team_id"], as_index=False).agg(
        moneyline_team=("price1", "mean")
    )

    team_odds = team_spreads.merge(team_ml, on=["game_id", "team_id"], how="outer")
    team_odds["game_id"] = team_odds["game_id"].astype(int)
    team_odds["team_id"] = team_odds["team_id"].astype(int)

    if save:
        _ensure_sidecar_dir()
        game_totals.to_parquet(GAME_ODDS_TOTALS_FILE, index=False)
        team_odds.to_parquet(GAME_ODDS_TEAM_FILE, index=False)

    return game_totals, team_odds


def build_team_extended_rolling(save: bool = True, window: int = 5) -> pd.DataFrame:
    """Lagged team pace/offense from TeamStatisticsExtended (pre-game only)."""
    teams = pd.read_csv(
        TEAM_STATS_EXTENDED_FILE,
        usecols=["gameId", "teamId", "gameDateTimeEst", "pace", "offensiveRating"],
        low_memory=False,
    )
    teams = teams.rename(
        columns={
            "gameId": "game_id",
            "teamId": "team_id",
            "gameDateTimeEst": "game_date",
            "pace": "team_ext_pace",
            "offensiveRating": "team_ext_off_rtg",
        }
    )
    teams["game_id"] = teams["game_id"].astype(int)
    teams["team_id"] = teams["team_id"].astype(int)
    teams["game_date"] = pd.to_datetime(teams["game_date"], errors="coerce")
    teams = teams.sort_values(["team_id", "game_date", "game_id"])

    grouped = teams.groupby("team_id", group_keys=False)
    teams["team_ext_pace_roll"] = grouped["team_ext_pace"].transform(
        lambda series: series.shift(1).rolling(window, min_periods=1).mean()
    )
    teams["team_ext_off_roll"] = grouped["team_ext_off_rtg"].transform(
        lambda series: series.shift(1).rolling(window, min_periods=1).mean()
    )

    rolling = teams[
        ["game_id", "team_id", "team_ext_pace_roll", "team_ext_off_roll"]
    ].copy()

    if save:
        _ensure_sidecar_dir()
        rolling.to_parquet(TEAM_EXT_ROLLING_FILE, index=False)

    return rolling


def build_playbyplay_summary(save: bool = True) -> pd.DataFrame:
    """Aggregate PlayByPlay.parquet in row-groups (never loads full file)."""
    if not PLAYBYPLAY_FILE.exists():
        return pd.DataFrame(columns=["game_id", "pbp_events", "pbp_max_lead"])

    parquet_file = pq.ParquetFile(PLAYBYPLAY_FILE)
    chunks: list[pd.DataFrame] = []

    for row_group in range(parquet_file.num_row_groups):
        batch = parquet_file.read_row_group(
            row_group, columns=["gameId", "scoreHome", "scoreAway"]
        ).to_pandas()
        batch["game_id"] = pd.to_numeric(batch["gameId"], errors="coerce")
        batch = batch.dropna(subset=["game_id"])
        batch["game_id"] = batch["game_id"].astype(int)
        batch["score_diff"] = (batch["scoreHome"] - batch["scoreAway"]).abs()

        summary = batch.groupby("game_id", as_index=False).agg(
            pbp_events=("game_id", "count"),
            pbp_max_lead=("score_diff", "max"),
        )
        chunks.append(summary)

    combined = pd.concat(chunks, ignore_index=True)
    game_summary = combined.groupby("game_id", as_index=False).agg(
        pbp_events=("pbp_events", "sum"),
        pbp_max_lead=("pbp_max_lead", "max"),
    )

    if save:
        _ensure_sidecar_dir()
        game_summary.to_parquet(GAME_PBP_FILE, index=False)

    return game_summary


def build_team_pbp_rolling(save: bool = True, window: int = 5) -> pd.DataFrame:
    """Lagged team blowout tendency from PBP summaries."""
    pbp = (
        pd.read_parquet(GAME_PBP_FILE)
        if GAME_PBP_FILE.exists()
        else build_playbyplay_summary(save=True)
    )

    teams = pd.read_csv(
        TEAM_STATS_FILE,
        usecols=["gameId", "teamId", "gameDate"],
        low_memory=False,
    )
    teams = teams.rename(
        columns={"gameId": "game_id", "teamId": "team_id", "gameDate": "game_date"}
    )
    teams["game_id"] = teams["game_id"].astype(int)
    teams["game_date"] = pd.to_datetime(teams["game_date"], errors="coerce")

    merged = teams.merge(pbp, on="game_id", how="left")
    merged = merged.sort_values(["team_id", "game_date", "game_id"])
    grouped = merged.groupby("team_id", group_keys=False)
    merged["team_pbp_blowout_roll"] = grouped["pbp_max_lead"].transform(
        lambda series: series.shift(1).rolling(window, min_periods=1).mean()
    )

    rolling = merged[["game_id", "team_id", "team_pbp_blowout_roll"]].copy()
    if save:
        _ensure_sidecar_dir()
        rolling.to_parquet(TEAM_PBP_ROLLING_FILE, index=False)

    return rolling


def build_games_context(save: bool = True) -> pd.DataFrame:
    games = pd.read_csv(
        GAMES_FILE,
        usecols=["gameId", "attendance", "arenaState"],
        low_memory=False,
    )
    games = games.rename(columns={"gameId": "game_id", "arenaState": "arena_state"})
    games["game_id"] = games["game_id"].astype(int)
    games["attendance"] = pd.to_numeric(games["attendance"], errors="coerce")
    games = games.drop_duplicates("game_id")

    if save:
        _ensure_sidecar_dir()
        games.to_parquet(GAMES_CONTEXT_FILE, index=False)

    return games


def build_player_availability_sidecar(save: bool = True) -> pd.DataFrame:
    """Rebuild corrected availability metrics (14-day window) for train-time join."""
    from backend.pipeline.availability import build_availability_calendar

    calendar = build_availability_calendar(save=True)
    sidecar = calendar[
        ["player_id", "game_date", "games_missed_last_14d", "availability_rate_10g"]
    ].copy()

    if save:
        _ensure_sidecar_dir()
        sidecar.to_parquet(PLAYER_AVAILABILITY_FILE, index=False)

    return sidecar


def build_teammate_absence_sidecar(
    save: bool = True, usage_threshold: float = HIGH_USAGE_THRESHOLD
) -> pd.DataFrame:
    """
    Sum pre-game usage of absent high-usage teammates per player-game.

    When star teammates are out, remaining players tend to see a usage bump.
    """
    if not CLEANED_GAMES_FILE.exists():
        return pd.DataFrame(
            columns=["player_id", "game_id", "playerteamId", "teammates_out_usage"]
        )

    played = pd.read_parquet(
        CLEANED_GAMES_FILE,
        columns=["player_id", "game_id", "playerteamId", "game_date", "usage_pct"],
    )
    played["game_date"] = pd.to_datetime(played["game_date"], errors="coerce")
    played = played.sort_values(["player_id", "game_date", "game_id"])
    played["usage_expanding"] = played.groupby("player_id", group_keys=False)[
        "usage_pct"
    ].transform(lambda series: series.shift(1).expanding(min_periods=1).mean())
    played["usage_expanding"] = played["usage_expanding"].fillna(0.0)

    raw = pd.read_csv(
        PLAYER_STATS_FILE,
        usecols=["personId", "gameId", "playerteamId", "comment", "numMinutes"],
        low_memory=False,
    )
    raw = raw.rename(
        columns={"personId": "player_id", "gameId": "game_id", "playerteamId": "playerteamId"}
    )
    comment = raw["comment"].fillna("")
    minutes = pd.to_numeric(raw["numMinutes"], errors="coerce").fillna(0)
    raw["is_dnp"] = comment.str.contains("DNP", case=False, regex=False) | (minutes <= 0)
    dnp = raw.loc[raw["is_dnp"], ["player_id", "game_id", "playerteamId"]].drop_duplicates()

    usage_lookup = played[["player_id", "game_id", "usage_expanding"]].drop_duplicates(
        subset=["player_id", "game_id"]
    )
    dnp = dnp.merge(usage_lookup, on=["player_id", "game_id"], how="left")
    dnp["usage_expanding"] = dnp["usage_expanding"].fillna(0.0)
    dnp = dnp.loc[dnp["usage_expanding"] >= usage_threshold]

    team_absent_usage = (
        dnp.groupby(["game_id", "playerteamId"], as_index=False)["usage_expanding"]
        .sum()
        .rename(columns={"usage_expanding": "teammates_out_usage"})
    )

    result = played[["player_id", "game_id", "playerteamId"]].merge(
        team_absent_usage, on=["game_id", "playerteamId"], how="left"
    )
    result["teammates_out_usage"] = result["teammates_out_usage"].fillna(0.0)

    if save:
        _ensure_sidecar_dir()
        result.to_parquet(TEAMMATE_ABSENCE_FILE, index=False)

    return result


def build_player_opponent_matchup_sidecar(save: bool = True, window: int = 5) -> pd.DataFrame:
    """Lagged rolling PTS average vs the same opponent (pre-game only)."""
    if not CLEANED_GAMES_FILE.exists():
        return pd.DataFrame(columns=["player_id", "game_id", "rolling_pts_vs_opp_5g"])

    games = pd.read_parquet(
        CLEANED_GAMES_FILE,
        columns=["player_id", "game_id", "opponentteamId", "game_date", "PTS"],
    )
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
    games = games.sort_values(["player_id", "opponentteamId", "game_date", "game_id"])
    grouped = games.groupby(["player_id", "opponentteamId"], group_keys=False)
    games["rolling_pts_vs_opp_5g"] = grouped["PTS"].transform(
        lambda series: series.shift(1).rolling(window, min_periods=1).mean()
    )

    result = games[["player_id", "game_id", "rolling_pts_vs_opp_5g"]].copy()
    result["rolling_pts_vs_opp_5g"] = result["rolling_pts_vs_opp_5g"].fillna(0.0)

    if save:
        _ensure_sidecar_dir()
        result.to_parquet(PLAYER_OPP_MATCHUP_FILE, index=False)

    return result


def build_all_sidecars(include_pbp: bool = True, include_availability: bool = True) -> None:
    """Build every lightweight sidecar table (one heavy file at a time)."""
    build_historical_odds_sidecar(save=True)
    build_team_extended_rolling(save=True)
    build_games_context(save=True)
    build_teammate_absence_sidecar(save=True)
    build_player_opponent_matchup_sidecar(save=True)
    if include_availability:
        build_player_availability_sidecar(save=True)
    if include_pbp:
        build_playbyplay_summary(save=True)
        build_team_pbp_rolling(save=True)


def join_sidecar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join pre-built sidecars onto a player-game frame (no full rebuild)."""
    merged = df.copy()
    pace_proxy = merged.get("team_pace_roll_5", pd.Series(0, index=merged.index)).fillna(
        0
    ) + merged.get("opp_pace_roll_5", pd.Series(0, index=merged.index)).fillna(0)

    if GAME_ODDS_TOTALS_FILE.exists():
        totals = pd.read_parquet(GAME_ODDS_TOTALS_FILE)
        merged = merged.merge(totals, on="game_id", how="left")

    if GAME_ODDS_TEAM_FILE.exists():
        team_odds = pd.read_parquet(GAME_ODDS_TEAM_FILE)
        merged = merged.merge(
            team_odds.rename(
                columns={
                    "team_id": "playerteamId",
                    "spread_team": "spread_home_hist",
                    "moneyline_team": "moneyline_home",
                }
            ),
            on=["game_id", "playerteamId"],
            how="left",
        )

    if "game_total_ou_hist" in merged.columns:
        merged["game_total_ou"] = merged["game_total_ou_hist"].combine_first(
            merged.get("game_total_ou")
        )
    merged["game_total_ou"] = merged.get("game_total_ou", pace_proxy).fillna(pace_proxy)

    if "spread_home_hist" in merged.columns:
        merged["spread_home"] = merged["spread_home_hist"].combine_first(
            merged.get("spread_home")
        )
    merged["spread_home"] = merged.get("spread_home", 0).fillna(0)
    merged["moneyline_home"] = merged.get("moneyline_home", 0).fillna(0)

    if TEAM_EXT_ROLLING_FILE.exists():
        ext = pd.read_parquet(TEAM_EXT_ROLLING_FILE)
        merged = merged.merge(
            ext.rename(columns={"team_id": "playerteamId"}),
            on=["game_id", "playerteamId"],
            how="left",
        )
        merged = merged.merge(
            ext.rename(
                columns={
                    "team_id": "opponentteamId",
                    "team_ext_pace_roll": "opp_ext_pace_roll",
                    "team_ext_off_roll": "opp_ext_off_roll",
                }
            )[["game_id", "opponentteamId", "opp_ext_pace_roll", "opp_ext_off_roll"]],
            on=["game_id", "opponentteamId"],
            how="left",
        )

    if TEAM_PBP_ROLLING_FILE.exists():
        pbp_roll = pd.read_parquet(TEAM_PBP_ROLLING_FILE)
        merged = merged.merge(
            pbp_roll.rename(columns={"team_id": "playerteamId"}),
            on=["game_id", "playerteamId"],
            how="left",
        )

    if GAMES_CONTEXT_FILE.exists():
        ctx = pd.read_parquet(GAMES_CONTEXT_FILE)
        merged = merged.merge(ctx, on="game_id", how="left")
        if "attendance" in merged.columns:
            merged["attendance"] = merged["attendance"].fillna(merged["attendance"].median())

    if PLAYER_AVAILABILITY_FILE.exists():
        avail = pd.read_parquet(PLAYER_AVAILABILITY_FILE)
        merged = merged.drop(
            columns=["games_missed_last_14d", "availability_rate_10g"], errors="ignore"
        )
        merged = merged.merge(avail, on=["player_id", "game_date"], how="left")

    if TEAMMATE_ABSENCE_FILE.exists():
        absence = pd.read_parquet(TEAMMATE_ABSENCE_FILE)
        merged = merged.merge(absence, on=["player_id", "game_id", "playerteamId"], how="left")

    if PLAYER_OPP_MATCHUP_FILE.exists():
        matchup = pd.read_parquet(PLAYER_OPP_MATCHUP_FILE)
        merged = merged.merge(matchup, on=["player_id", "game_id"], how="left")

    merged = _attach_cached_live_odds(merged)

    for col in [
        "team_ext_pace_roll",
        "team_ext_off_roll",
        "opp_ext_pace_roll",
        "opp_ext_off_roll",
        "team_pbp_blowout_roll",
        "attendance",
        "teammates_out_usage",
        "rolling_pts_vs_opp_5g",
        "games_missed_last_14d",
        "availability_rate_10g",
        "started_last_game",
    ]:
        if col in merged.columns:
            if col in {"games_missed_last_14d", "teammates_out_usage", "rolling_pts_vs_opp_5g"}:
                merged[col] = merged[col].fillna(0.0)
            elif col == "availability_rate_10g":
                merged[col] = merged[col].fillna(1.0)
            elif col == "started_last_game":
                merged[col] = merged[col].fillna(0.0)
            else:
                merged[col] = merged[col].fillna(merged[col].median())

    return merged


def _attach_cached_live_odds(df: pd.DataFrame) -> pd.DataFrame:
    """Fill odds gaps from appended live Odds API snapshots (2019+ seasons)."""
    history_path = ODDS_HISTORY_FILE
    if not history_path.exists():
        return df

    history = pd.read_parquet(history_path)
    if history.empty or "game_date" not in history.columns:
        return df

    from backend.pipeline.ingest.odds import build_player_game_odds_lookup

    history["game_date"] = pd.to_datetime(history["game_date"], errors="coerce").dt.normalize()
    consensus = (
        history.sort_values("snapshot_at" if "snapshot_at" in history.columns else "game_date")
        .groupby(["game_date", "home_team_full", "away_team_full"], as_index=False)
        .agg(
            game_total_ou=("game_total_ou", "mean"),
            spread_home=("spread_home", "mean"),
        )
    )
    return build_player_game_odds_lookup(df, consensus)
