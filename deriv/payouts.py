# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Local cache of live-quoted payout data.

Payouts are point-in-time - Deriv can reprice at any moment - so a
mispricing result is only ever validated against payouts *as observed when
the snapshot was taken*. Re-fetch periodically rather than trusting an old
snapshot indefinitely.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import CACHE_DIR
from deriv.client import DerivAPIError, DerivClient

DIGIT_OVER_UNDER_BARRIERS = range(0, 10)
DIGIT_MATCH_DIFFER_DIGITS = range(0, 10)


def _contracts_for_path(symbol: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{symbol}_contracts_for.json"


def _digit_payouts_path(symbol: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{symbol}_digit_payouts.json"


async def fetch_and_cache_contracts_for(client: DerivClient, symbol: str) -> dict[str, Any]:
    msg = await client.contracts_for(symbol)
    data = msg.get("contracts_for", {})
    _contracts_for_path(symbol).write_text(json.dumps(data), encoding="utf-8")
    return data


def load_contracts_for(symbol: str) -> dict[str, Any] | None:
    path = _contracts_for_path(symbol)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


async def fetch_and_cache_digit_payouts(
    client: DerivClient,
    symbol: str,
    *,
    stake: float = 1.0,
    currency: str = "USD",
    duration: int = 1,
    duration_unit: str = "t",
) -> dict[str, Any]:
    """Quote every DIGITOVER/UNDER/MATCH/DIFF barrier for `symbol` via `proposal` and cache the payouts.

    Invalid barriers (e.g. DIGITOVER barrier=9, which is never offered since
    it implies 0% win probability by construction) are skipped rather than
    treated as an error.
    """
    result: dict[str, Any] = {"_stake": stake, "_currency": currency, "_duration": duration, "_duration_unit": duration_unit}

    async def _quote(contract_type: str, barrier: int) -> float | None:
        try:
            msg = await client.proposal(
                underlying_symbol=symbol,
                contract_type=contract_type,
                amount=stake,
                basis="stake",
                currency=currency,
                duration=duration,
                duration_unit=duration_unit,
                barrier=str(barrier),
            )
        except DerivAPIError:
            return None
        payout = msg.get("proposal", {}).get("payout")
        return float(payout) if payout is not None else None

    for contract_type in ("DIGITOVER", "DIGITUNDER", "DIGITMATCH", "DIGITDIFF"):
        barriers = DIGIT_OVER_UNDER_BARRIERS if contract_type in ("DIGITOVER", "DIGITUNDER") else DIGIT_MATCH_DIFFER_DIGITS
        table: dict[str, float] = {}
        for barrier in barriers:
            payout = await _quote(contract_type, barrier)
            if payout is not None:
                table[str(barrier)] = payout
        result[contract_type] = table

    _digit_payouts_path(symbol).write_text(json.dumps(result), encoding="utf-8")
    return result


def load_digit_payouts(symbol: str) -> dict[str, Any] | None:
    path = _digit_payouts_path(symbol)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def duration_tag(duration: int, duration_unit: str) -> str:
    return f"{duration}{duration_unit}"


def _rise_fall_payouts_path(symbol: str, duration: int, duration_unit: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{symbol}_rise_fall_payouts_{duration_tag(duration, duration_unit)}.json"


async def fetch_and_cache_rise_fall_payouts(
    client: DerivClient,
    symbol: str,
    *,
    stake: float = 1.0,
    currency: str = "USD",
    duration: int = 5,
    duration_unit: str = "t",
) -> dict[str, Any]:
    """Quote plain (zero-barrier) CALL/PUT - i.e. Rise/Fall - for `symbol` at a given contract
    duration and cache the payout. Cached per-duration (not one flat file) because a hypothesis
    predicting a 1-minute candle's direction and one predicting a single tick's direction need
    payouts quoted at matching horizons - mixing them would silently compute the wrong breakeven.

    Used by direction-based hypothesis families instead of assuming 50%
    (PROJECT_POSTMORTEM.md Checklist B #3).
    """
    result: dict[str, Any] = {"_stake": stake, "_currency": currency, "_duration": duration, "_duration_unit": duration_unit}

    for contract_type in ("CALL", "PUT"):
        try:
            msg = await client.proposal(
                underlying_symbol=symbol,
                contract_type=contract_type,
                amount=stake,
                basis="stake",
                currency=currency,
                duration=duration,
                duration_unit=duration_unit,
            )
        except DerivAPIError:
            continue
        payout = msg.get("proposal", {}).get("payout")
        if payout is not None:
            result[contract_type] = float(payout)

    _rise_fall_payouts_path(symbol, duration, duration_unit).write_text(json.dumps(result), encoding="utf-8")
    return result


def load_rise_fall_payouts(symbol: str, *, duration: int = 5, duration_unit: str = "t") -> dict[str, Any] | None:
    path = _rise_fall_payouts_path(symbol, duration, duration_unit)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _higher_lower_payouts_path(symbol: str, duration: int, duration_unit: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{symbol}_higher_lower_payouts_{duration_tag(duration, duration_unit)}.json"


async def fetch_and_cache_higher_lower_payouts(
    client: DerivClient,
    symbol: str,
    *,
    pip_decimals: int,
    pip_offsets: tuple[int, ...] = (10, 25, 50, 100),
    stake: float = 1.0,
    currency: str = "USD",
    duration: int = 5,
    duration_unit: str = "t",
) -> dict[str, Any]:
    """Quote HIGHER/LOWER at several barrier distances (in units of the symbol's own
    real pip size - see deriv/precision.py, do not hardcode a fixed decimal offset
    across symbols with different price scales) and cache the payouts.

    A single snapshot payout is used as the breakeven reference for every historical
    entry point the hypothesis evaluates (same simplification as rise/fall payouts) -
    Deriv reprices this contract relative to current spot each time, so this is only
    as good as "the barrier distance was priced similarly across the sampled period",
    not a per-entry live requote.
    """
    result: dict[str, Any] = {
        "_stake": stake,
        "_currency": currency,
        "_duration": duration,
        "_duration_unit": duration_unit,
        "_pip_decimals": pip_decimals,
    }
    pip_size = 10**-pip_decimals

    async def _quote(contract_type: str, offset_pips: int) -> float | None:
        sign = "+" if contract_type == "HIGHER" else "-"
        barrier = f"{sign}{offset_pips * pip_size:.{pip_decimals}f}"
        try:
            msg = await client.proposal(
                underlying_symbol=symbol,
                contract_type=contract_type,
                amount=stake,
                basis="stake",
                currency=currency,
                duration=duration,
                duration_unit=duration_unit,
                barrier=barrier,
            )
        except DerivAPIError:
            return None
        payout = msg.get("proposal", {}).get("payout")
        return float(payout) if payout is not None else None

    for contract_type in ("HIGHER", "LOWER"):
        table: dict[str, float] = {}
        for offset_pips in pip_offsets:
            payout = await _quote(contract_type, offset_pips)
            if payout is not None:
                table[str(offset_pips)] = payout
        result[contract_type] = table

    _higher_lower_payouts_path(symbol, duration, duration_unit).write_text(json.dumps(result), encoding="utf-8")
    return result


def load_higher_lower_payouts(symbol: str, *, duration: int = 5, duration_unit: str = "t") -> dict[str, Any] | None:
    path = _higher_lower_payouts_path(symbol, duration, duration_unit)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
