"""Scrape current NBA injury reports from Basketball Reference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from backend.pipeline.config import INJURIES_CACHE_FILE, RAW_DATA_DIR
from backend.pipeline.ingest.team_names import normalize_player_name

INJURIES_URL = "https://www.basketball-reference.com/friv/injuries.fcgi"
USER_AGENT = "Mozilla/5.0 (compatible; NBA-Performance-Sentinel/1.0)"


def _parse_status(description: str) -> str:
    text = description.lower()
    if "out for season" in text or text.startswith("out"):
        return "out"
    if "doubtful" in text:
        return "doubtful"
    if "questionable" in text:
        return "questionable"
    if "probable" in text:
        return "probable"
    if "day-to-day" in text or "day to day" in text:
        return "day_to_day"
    return "unknown"


def fetch_current_injuries(save: bool = True) -> pd.DataFrame:
    response = requests.get(INJURIES_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    table = soup.find("table", id="injuries")
    if table is None or table.tbody is None:
        return pd.DataFrame(columns=["player_name", "team", "status", "injury_note"])

    rows: list[dict] = []
    for row in table.tbody.find_all("tr"):
        cells = row.find_all(["th", "td"])
        if len(cells) < 4:
            continue
        player_name = cells[0].get_text(strip=True)
        team = cells[1].get_text(strip=True)
        note = cells[3].get_text(strip=True)
        rows.append(
            {
                "player_name": player_name,
                "player_name_norm": normalize_player_name(player_name),
                "team": team,
                "status": _parse_status(note),
                "injury_note": note,
                "scraped_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    injuries = pd.DataFrame(rows)

    if save and not injuries.empty:
        INJURIES_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        injuries.to_parquet(INJURIES_CACHE_FILE, index=False)
        injuries.to_csv(RAW_DATA_DIR / "injuries" / "current_injuries.csv", index=False)

    return injuries


def load_cached_injuries() -> pd.DataFrame:
    if INJURIES_CACHE_FILE.exists():
        return pd.read_parquet(INJURIES_CACHE_FILE)
    return pd.DataFrame()


def attach_injury_flags(df: pd.DataFrame, injuries: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Attach injury availability flags.

    For historical rows, uses return-from-absence heuristics.
    For the latest snapshot per player, merges scraped injury status when available.
    """
    merged = df.copy()
    merged["returning_from_absence"] = (merged["days_rest"] >= 7).astype(int)
    merged["injury_risk_flag"] = (merged["days_rest"] >= 10).astype(int)

    if injuries is None:
        injuries = load_cached_injuries()
    if injuries.empty:
        merged["injury_status_code"] = 0
        return merged

    status_map = {
        "out": 3,
        "doubtful": 2,
        "questionable": 1,
        "day_to_day": 1,
        "probable": 0,
        "unknown": 0,
    }
    injuries = injuries.copy()
    injuries["injury_status_code"] = injuries["status"].map(status_map).fillna(0).astype(int)

    latest_injuries = injuries.sort_values("scraped_at").drop_duplicates(
        "player_name_norm", keep="last"
    )
    merged["player_name_norm"] = merged["player_name"].map(normalize_player_name)

    # Only apply scraped injuries to recent games (last 30 days) to avoid leakage.
    recent_cutoff = merged["game_date"].max() - pd.Timedelta(days=30)
    merged = merged.merge(
        latest_injuries[["player_name_norm", "injury_status_code"]],
        on="player_name_norm",
        how="left",
    )
    merged.loc[merged["game_date"] < recent_cutoff, "injury_status_code"] = 0
    merged["injury_status_code"] = merged["injury_status_code"].fillna(0).astype(int)
    return merged.drop(columns=["player_name_norm"], errors="ignore")
