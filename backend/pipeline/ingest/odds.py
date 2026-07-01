"""Fetch and cache NBA betting lines from The Odds API."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from backend.pipeline.config import ODDS_CACHE_FILE, ODDS_HISTORY_FILE, RAW_DATA_DIR
from backend.pipeline.ingest.team_names import to_full_team_name

load_dotenv()

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = "basketball_nba"


def _api_key() -> str:
    key = os.getenv("ODDS_API_KEY", "")
    if not key:
        raise ValueError("ODDS_API_KEY is not set. Add it to your .env file.")
    return key


def _extract_market_lines(bookmakers: list[dict], market_key: str) -> list[float]:
    values: list[float] = []
    for book in bookmakers:
        for market in book.get("markets", []):
            if market.get("key") != market_key:
                continue
            for outcome in market.get("outcomes", []):
                point = outcome.get("point")
                if point is not None:
                    values.append(float(point))
    return values


def _parse_odds_payload(games: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for game in games:
        bookmakers = game.get("bookmakers", [])
        totals = _extract_market_lines(bookmakers, "totals")
        spreads = _extract_market_lines(bookmakers, "spreads")

        home_team = game.get("home_team")
        away_team = game.get("away_team")
        commence = pd.to_datetime(game.get("commence_time"), utc=True, errors="coerce")

        rows.append(
            {
                "odds_event_id": game.get("id"),
                "commence_time": commence,
                "game_date": commence.tz_convert(None).normalize() if pd.notna(commence) else pd.NaT,
                "home_team_full": home_team,
                "away_team_full": away_team,
                "game_total_ou": float(sum(totals) / len(totals)) if totals else None,
                "spread_home": float(sum(spreads) / len(spreads)) if spreads else None,
                "bookmaker_count": len(bookmakers),
            }
        )

    return pd.DataFrame(rows)


def append_odds_snapshot(odds_df: pd.DataFrame) -> pd.DataFrame:
    """Append a live odds pull to the rolling history log (deduped by event + snapshot day)."""
    if odds_df.empty:
        return pd.DataFrame()

    snapshot = odds_df.copy()
    snapshot["snapshot_at"] = datetime.now(timezone.utc)
    snapshot["snapshot_date"] = snapshot["snapshot_at"].dt.normalize()

    if ODDS_HISTORY_FILE.exists():
        history = pd.read_parquet(ODDS_HISTORY_FILE)
        combined = pd.concat([history, snapshot], ignore_index=True)
    else:
        combined = snapshot

    dedupe_keys = ["odds_event_id", "snapshot_date"]
    if "odds_event_id" not in combined.columns:
        dedupe_keys = ["game_date", "home_team_full", "away_team_full", "snapshot_date"]

    combined = combined.drop_duplicates(subset=dedupe_keys, keep="last")
    ODDS_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(ODDS_HISTORY_FILE, index=False)
    return combined


def fetch_and_cache_odds(save: bool = True, append_history: bool = True) -> pd.DataFrame:
    """Fetch live odds, update cache, and optionally append to season history."""
    odds_df = fetch_current_odds(save=save)
    if append_history and not odds_df.empty:
        append_odds_snapshot(odds_df)
    return odds_df


def load_odds_history() -> pd.DataFrame:
    if ODDS_HISTORY_FILE.exists():
        return pd.read_parquet(ODDS_HISTORY_FILE)
    return pd.DataFrame()


def fetch_current_odds(save: bool = True) -> pd.DataFrame:
    """
    Pull upcoming NBA odds (totals + spreads) from The Odds API.

    Historical odds require a paid Odds API plan. Training uses a pace-based
  proxy when live odds are unavailable.
    """
    response = requests.get(
        f"{ODDS_API_BASE}/sports/{SPORT_KEY}/odds",
        params={
            "apiKey": _api_key(),
            "regions": "us",
            "markets": "totals,spreads",
            "oddsFormat": "american",
        },
        timeout=30,
    )
    response.raise_for_status()

    games = response.json()
    odds_df = _parse_odds_payload(games)

    if save:
        ODDS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "requests_remaining": response.headers.get("x-requests-remaining"),
            "games": games,
            "parsed": odds_df.to_dict(orient="records"),
        }
        ODDS_CACHE_FILE.write_text(json.dumps(payload, default=str, indent=2))
        odds_df.to_parquet(RAW_DATA_DIR / "odds" / "current_odds.parquet", index=False)

    return odds_df


def load_cached_odds() -> pd.DataFrame:
    parquet_path = RAW_DATA_DIR / "odds" / "current_odds.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if ODDS_CACHE_FILE.exists():
        payload = json.loads(ODDS_CACHE_FILE.read_text())
        return pd.DataFrame(payload.get("parsed", []))
    return pd.DataFrame()


def build_player_game_odds_lookup(df: pd.DataFrame, odds_df: pd.DataFrame) -> pd.DataFrame:
    """Attach odds lines to player-game rows via team + date matching."""
    pace_proxy = df["team_pace_roll_5"].fillna(0) + df["opp_pace_roll_5"].fillna(0)
    if odds_df.empty:
        df["game_total_ou"] = pace_proxy
        df["spread_home"] = 0.0
        df["odds_available"] = 0
        return df

    odds = odds_df.copy()
    odds["game_date"] = pd.to_datetime(odds["game_date"], errors="coerce").dt.normalize()

    player_games = df.copy()
    player_games["game_date_norm"] = pd.to_datetime(player_games["game_date"], errors="coerce").dt.normalize()
    player_games["player_team_full"] = player_games["Tm"].map(to_full_team_name)
    player_games["opponent_team_full"] = player_games["opponentteamName"].map(to_full_team_name)

    home_lookup = odds.rename(
        columns={
            "game_date": "odds_game_date",
            "home_team_full": "player_team_full",
            "away_team_full": "opponent_team_full",
            "game_total_ou": "odds_total_home",
            "spread_home": "odds_spread_home",
        }
    )[["odds_game_date", "player_team_full", "opponent_team_full", "odds_total_home", "odds_spread_home"]]

    away_lookup = odds.rename(
        columns={
            "game_date": "odds_game_date",
            "away_team_full": "player_team_full",
            "home_team_full": "opponent_team_full",
            "game_total_ou": "odds_total_away",
            "spread_home": "odds_spread_raw",
        }
    )[["odds_game_date", "player_team_full", "opponent_team_full", "odds_total_away", "odds_spread_raw"]]
    away_lookup["odds_spread_away"] = -away_lookup["odds_spread_raw"].fillna(0)

    merged = player_games.merge(
        home_lookup,
        left_on=["game_date_norm", "player_team_full", "opponent_team_full"],
        right_on=["odds_game_date", "player_team_full", "opponent_team_full"],
        how="left",
    )
    merged = merged.merge(
        away_lookup,
        left_on=["game_date_norm", "player_team_full", "opponent_team_full"],
        right_on=["odds_game_date", "player_team_full", "opponent_team_full"],
        how="left",
        suffixes=("", "_away"),
    )

    merged["game_total_ou"] = merged["odds_total_home"].combine_first(merged["odds_total_away"])
    merged["spread_home"] = merged["odds_spread_home"].combine_first(merged["odds_spread_away"])
    merged["game_total_ou"] = merged["game_total_ou"].fillna(pace_proxy)
    merged["spread_home"] = merged["spread_home"].fillna(0.0)
    merged["odds_available"] = (
        merged["odds_total_home"].notna() | merged["odds_total_away"].notna()
    ).astype(int)

    drop_cols = [
        "game_date_norm",
        "player_team_full",
        "opponent_team_full",
        "odds_total_home",
        "odds_spread_home",
        "odds_total_away",
        "odds_spread_raw",
        "odds_spread_away",
        "odds_game_date",
        "odds_game_date_away",
    ]
    return merged.drop(columns=[col for col in drop_cols if col in merged.columns])
