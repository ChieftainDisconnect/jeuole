"""Paginated historical candle/tick fetch with a local parquet cache.

Deriv silently caps `ticks_history` at 1000 rows per request with no error
(PROJECT_POSTMORTEM.md #8) - pagination here walks backward via `end`. Before
this is trusted for anything real, run scripts/diagnostic_auth.py, which
fetches two adjacent pages and checks the boundary is exactly one
candle-width apart (no gap, no overlap) rather than assuming `end`'s
inclusive/exclusive semantics.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import CACHE_DIR
from deriv.client import DerivClient

CANDLE_COLUMNS = ["epoch", "open", "high", "low", "close"]
TICK_COLUMNS = ["epoch", "price"]


def cache_path(symbol: str, style: str, granularity: int = 0) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"candles_{granularity}" if style == "candles" else "ticks"
    return CACHE_DIR / f"{symbol}_{suffix}.parquet"


def _parse_candles(msg: dict) -> pd.DataFrame:
    raw = msg.get("candles", [])
    rows = [
        {
            # historical snapshots only ever carry `epoch` - `open_time` is a
            # live-push-only field (PROJECT_POSTMORTEM.md #7).
            "epoch": int(c.get("epoch", c.get("open_time"))),
            "open": float(c["open"]),
            "high": float(c["high"]),
            "low": float(c["low"]),
            "close": float(c["close"]),
        }
        for c in raw
    ]
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def _parse_ticks(msg: dict) -> pd.DataFrame:
    history = msg.get("history", {})
    times = history.get("times", [])
    prices = history.get("prices", [])
    return pd.DataFrame({"epoch": [int(t) for t in times], "price": [float(p) for p in prices]})


async def fetch_candles(
    client: DerivClient,
    symbol: str,
    *,
    granularity: int = 60,
    total_count: int,
    page_size: int = 1000,
) -> pd.DataFrame:
    pages: list[pd.DataFrame] = []
    end: int | str = "latest"
    collected = 0
    while collected < total_count:
        this_page = min(page_size, total_count - collected)
        msg = await client.ticks_history(symbol, style="candles", granularity=granularity, count=this_page, end=end)
        df = _parse_candles(msg)
        if df.empty:
            break
        pages.append(df)
        collected += len(df)
        end = int(df["epoch"].min()) - granularity
        if len(df) < this_page:
            break
    if not pages:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    return (
        pd.concat(pages, ignore_index=True)
        .drop_duplicates(subset="epoch")
        .sort_values("epoch")
        .reset_index(drop=True)
    )


async def fetch_ticks(
    client: DerivClient,
    symbol: str,
    *,
    total_count: int,
    page_size: int = 1000,
) -> pd.DataFrame:
    pages: list[pd.DataFrame] = []
    end: int | str = "latest"
    collected = 0
    while collected < total_count:
        this_page = min(page_size, total_count - collected)
        msg = await client.ticks_history(symbol, style="ticks", count=this_page, end=end)
        df = _parse_ticks(msg)
        if df.empty:
            break
        pages.append(df)
        collected += len(df)
        end = int(df["epoch"].min()) - 1
        if len(df) < this_page:
            break
    if not pages:
        return pd.DataFrame(columns=TICK_COLUMNS)
    return (
        pd.concat(pages, ignore_index=True)
        .drop_duplicates(subset="epoch")
        .sort_values("epoch")
        .reset_index(drop=True)
    )


def load_cache(symbol: str, style: str, granularity: int = 0) -> pd.DataFrame | None:
    path = cache_path(symbol, style, granularity)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def save_cache(df: pd.DataFrame, symbol: str, style: str, granularity: int = 0) -> pd.DataFrame:
    path = cache_path(symbol, style, granularity)
    existing = load_cache(symbol, style, granularity)
    merged = df if existing is None else pd.concat([existing, df], ignore_index=True)
    merged = merged.drop_duplicates(subset="epoch").sort_values("epoch").reset_index(drop=True)
    merged.to_parquet(path, index=False)
    return merged


async def get_candles(
    client: DerivClient,
    symbol: str,
    *,
    granularity: int = 60,
    total_count: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return at least `total_count` most-recent candles, using and extending the local cache."""
    cached = None if force_refresh else load_cache(symbol, "candles", granularity)
    if cached is not None and len(cached) >= total_count:
        return cached.tail(total_count).reset_index(drop=True)
    fresh = await fetch_candles(client, symbol, granularity=granularity, total_count=total_count, page_size=1000)
    merged = save_cache(fresh, symbol, "candles", granularity)
    return merged.tail(total_count).reset_index(drop=True)


async def get_ticks(
    client: DerivClient,
    symbol: str,
    *,
    total_count: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cached = None if force_refresh else load_cache(symbol, "ticks")
    if cached is not None and len(cached) >= total_count:
        return cached.tail(total_count).reset_index(drop=True)
    fresh = await fetch_ticks(client, symbol, total_count=total_count, page_size=1000)
    merged = save_cache(fresh, symbol, "ticks")
    return merged.tail(total_count).reset_index(drop=True)
