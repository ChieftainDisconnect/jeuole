# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Registry of Deriv synthetic-index symbols this project researches.

This is a catalog of *what to ask about*, not a hardcoded source of truth for
contract availability or payouts - those must always come from a live
`contracts_for`/`proposal` call (see RESEARCH_FINDINGS.md section 4: Boom/Crash
looked tradable via Rise/Fall from price data alone, and wasn't - only a live
`contracts_for` call caught that).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SymbolInfo:
    code: str
    display_name: str
    family: str
    notes: str = ""


VOLATILITY = [
    SymbolInfo("R_10", "Volatility 10 Index", "volatility"),
    SymbolInfo("R_25", "Volatility 25 Index", "volatility"),
    SymbolInfo("R_50", "Volatility 50 Index", "volatility"),
    SymbolInfo("R_75", "Volatility 75 Index", "volatility", notes="pip_size confirmed 4 decimals live"),
    SymbolInfo("R_100", "Volatility 100 Index", "volatility"),
    SymbolInfo("1HZ10V", "Volatility 10 (1s) Index", "volatility_1s"),
    SymbolInfo("1HZ25V", "Volatility 25 (1s) Index", "volatility_1s"),
    SymbolInfo("1HZ50V", "Volatility 50 (1s) Index", "volatility_1s"),
    SymbolInfo("1HZ75V", "Volatility 75 (1s) Index", "volatility_1s"),
    SymbolInfo("1HZ100V", "Volatility 100 (1s) Index", "volatility_1s"),
]

JUMP = [
    SymbolInfo("JD10", "Jump 10 Index", "jump"),
    SymbolInfo("JD25", "Jump 25 Index", "jump"),
    SymbolInfo("JD50", "Jump 50 Index", "jump"),
    SymbolInfo("JD75", "Jump 75 Index", "jump"),
    SymbolInfo("JD100", "Jump 100 Index", "jump"),
]

BULL_BEAR = [
    SymbolInfo("RDBULL", "Bull Market Index", "bull_bear"),
    SymbolInfo("RDBEAR", "Bear Market Index", "bull_bear"),
]

BOOM_CRASH = [
    SymbolInfo("BOOM1000", "Boom 1000 Index", "boom_crash", notes="ACCU/MULT only, no Rise/Fall - confirmed live"),
    SymbolInfo("BOOM500", "Boom 500 Index", "boom_crash"),
    SymbolInfo("BOOM300N", "Boom 300 Index", "boom_crash"),
    SymbolInfo("CRASH1000", "Crash 1000 Index", "boom_crash", notes="ACCU/MULT only, no Rise/Fall - confirmed live"),
    SymbolInfo("CRASH500", "Crash 500 Index", "boom_crash"),
    SymbolInfo("CRASH300N", "Crash 300 Index", "boom_crash"),
]

STEP = [
    SymbolInfo("stpRNG", "Step Index", "step", notes="never tested in prior research phase"),
]

RANGE_BREAK = [
    SymbolInfo("RB100", "Range Break 100 Index", "range_break", notes="MULTUP/MULTDOWN only - no Rise/Fall, Digits, or ACCU - confirmed live"),
    SymbolInfo("RB200", "Range Break 200 Index", "range_break", notes="MULTUP/MULTDOWN only - no Rise/Fall, Digits, or ACCU - confirmed live"),
]

ALL_SYMBOLS: list[SymbolInfo] = VOLATILITY + JUMP + BULL_BEAR + BOOM_CRASH + STEP + RANGE_BREAK

BY_CODE: dict[str, SymbolInfo] = {s.code: s for s in ALL_SYMBOLS}


def symbols_in_family(family: str) -> list[SymbolInfo]:
    return [s for s in ALL_SYMBOLS if s.family == family]


# Confirmed live via contracts_for (not assumed): these two families offer only
# ACCU/MULTUP/MULTDOWN, no CALL/PUT - so no hypothesis can bet on their Rise/Fall
# direction. Any family generating a Rise/Fall-style bet (direction_regime,
# microstructure's "follower" symbol, instrument_families' direction battery) must
# exclude symbols in these families or every such hypothesis instance is a guaranteed,
# permanent insufficient_data - wasting batch slots forever rather than just once.
NO_RISE_FALL_FAMILIES = {"boom_crash", "range_break"}


def supports_rise_fall(symbol_code: str) -> bool:
    info = BY_CODE.get(symbol_code)
    return info is not None and info.family not in NO_RISE_FALL_FAMILIES


# Contract-type short names as they appear in `contracts_for` / `proposal`
# responses. Kept here purely as a lookup vocabulary for hypothesis code -
# never assume a symbol supports a given type without checking `contracts_for`.
CONTRACT_TYPES = {
    "rise_fall": ("CALL", "PUT"),
    "higher_lower": ("HIGHER", "LOWER"),  # confirmed live on R_75 - distinct contract_type strings, not CALL/PUT with a barrier
    "touch_no_touch": ("ONETOUCH", "NOTOUCH"),
    "digit_match_differ": ("DIGITMATCH", "DIGITDIFF"),
    "digit_over_under": ("DIGITOVER", "DIGITUNDER"),
    "digit_odd_even": ("DIGITODD", "DIGITEVEN"),
    "accumulator": ("ACCU",),
    "multiplier": ("MULTUP", "MULTDOWN"),
}
