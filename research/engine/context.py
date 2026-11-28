# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Assembles cached market data into per-symbol contexts hypothesis families
evaluate against. Batch runs work purely off the local cache (populated by
scripts/fetch_historical.py and scripts/fetch_payouts.py) - no live API calls
happen mid-batch, so a batch is fast, repeatable, and doesn't hammer the API
on every run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from deriv import historical, payouts, precision

# Rise/Fall payouts are cached per contract duration - a hypothesis betting on
# a 1-minute candle and one betting on a single tick need payouts quoted at
# matching horizons (see deriv/payouts.py). Keep this list in sync with
# whatever scripts/fetch_payouts.py fetches.
RISE_FALL_DURATIONS: list[tuple[int, str]] = [(1, "m"), (1, "t"), (5, "t")]
# Deriv rejects HIGHER/LOWER tick-count contracts outside 5-10 ticks (confirmed live).
HIGHER_LOWER_DURATIONS: list[tuple[int, str]] = [(5, "t"), (10, "t")]


@dataclass
class MarketContext:
    primary_symbol: str
    primary_candles: pd.DataFrame | None
    ticks: pd.DataFrame | None
    pip_decimals: int | None
    digit_payouts: dict | None
    contracts_for: dict | None
    # duration_tag ("1m", "1t", "5t", ...) -> {"CALL": payout, "PUT": payout, "_stake": ...}
    rise_fall_payouts: dict[str, dict]
    # duration_tag -> {"HIGHER": {"10": payout, ...}, "LOWER": {...}, "_pip_decimals": ...}
    higher_lower_payouts: dict[str, dict] = field(default_factory=dict)
    all_candles: dict[str, pd.DataFrame] = field(default_factory=dict)
    # symbol -> duration_tag -> payout dict, for cross-symbol hypotheses betting on a secondary symbol
    all_rise_fall_payouts: dict[str, dict[str, dict]] = field(default_factory=dict)

    def rise_fall(self, duration: int, duration_unit: str) -> dict | None:
        return self.rise_fall_payouts.get(payouts.duration_tag(duration, duration_unit))

    def rise_fall_for(self, symbol: str, duration: int, duration_unit: str) -> dict | None:
        return self.all_rise_fall_payouts.get(symbol, {}).get(payouts.duration_tag(duration, duration_unit))

    def higher_lower(self, duration: int, duration_unit: str) -> dict | None:
        return self.higher_lower_payouts.get(payouts.duration_tag(duration, duration_unit))


@dataclass
class Universe:
    granularity: int
    candles: dict[str, pd.DataFrame]
    ticks: dict[str, pd.DataFrame]
    pip_decimals: dict[str, int]
    digit_payouts: dict[str, dict]
    rise_fall_payouts: dict[str, dict[str, dict]]
    higher_lower_payouts: dict[str, dict[str, dict]]
    contracts_for: dict[str, dict]

    def context_for(self, symbol: str) -> MarketContext:
        return MarketContext(
            primary_symbol=symbol,
            primary_candles=self.candles.get(symbol),
            ticks=self.ticks.get(symbol),
            pip_decimals=self.pip_decimals.get(symbol),
            digit_payouts=self.digit_payouts.get(symbol),
            contracts_for=self.contracts_for.get(symbol),
            rise_fall_payouts=self.rise_fall_payouts.get(symbol, {}),
            higher_lower_payouts=self.higher_lower_payouts.get(symbol, {}),
            all_candles=self.candles,
            all_rise_fall_payouts=self.rise_fall_payouts,
        )


def load_universe(symbols: list[str], *, granularity: int = 60) -> Universe:
    candles: dict[str, pd.DataFrame] = {}
    ticks: dict[str, pd.DataFrame] = {}
    pip_decimals: dict[str, int] = {}
    digit_payouts: dict[str, dict] = {}
    rise_fall_payouts: dict[str, dict[str, dict]] = {}
    higher_lower_payouts: dict[str, dict[str, dict]] = {}
    contracts_for: dict[str, dict] = {}

    for symbol in symbols:
        c = historical.load_cache(symbol, "candles", granularity)
        if c is not None and not c.empty:
            candles[symbol] = c.sort_values("epoch").reset_index(drop=True)

        t = historical.load_cache(symbol, "ticks")
        if t is not None and not t.empty:
            ticks[symbol] = t.sort_values("epoch").reset_index(drop=True)
            detected = precision.detect_decimals(t["price"])
            if detected is not None:
                pip_decimals[symbol] = detected

        dp = payouts.load_digit_payouts(symbol)
        if dp is not None:
            digit_payouts[symbol] = dp

        by_duration: dict[str, dict] = {}
        for duration, unit in RISE_FALL_DURATIONS:
            rf = payouts.load_rise_fall_payouts(symbol, duration=duration, duration_unit=unit)
            if rf is not None:
                by_duration[payouts.duration_tag(duration, unit)] = rf
        if by_duration:
            rise_fall_payouts[symbol] = by_duration

        hl_by_duration: dict[str, dict] = {}
        for duration, unit in HIGHER_LOWER_DURATIONS:
            hl = payouts.load_higher_lower_payouts(symbol, duration=duration, duration_unit=unit)
            if hl is not None:
                hl_by_duration[payouts.duration_tag(duration, unit)] = hl
        if hl_by_duration:
            higher_lower_payouts[symbol] = hl_by_duration

        cf = payouts.load_contracts_for(symbol)
        if cf is not None:
            contracts_for[symbol] = cf

    return Universe(
        granularity=granularity,
        candles=candles,
        ticks=ticks,
        pip_decimals=pip_decimals,
        digit_payouts=digit_payouts,
        rise_fall_payouts=rise_fall_payouts,
        higher_lower_payouts=higher_lower_payouts,
        contracts_for=contracts_for,
    )
