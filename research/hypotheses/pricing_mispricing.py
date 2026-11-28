# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Payout/pricing mispricing hypothesis family.

Digits Over/Under/Match/Differ have a fully observable ground truth (the
last digit of every tick) with no path-dependency, unlike Touch/No-Touch or
Higher/Lower which would need intra-candle price-path simulation this
project doesn't attempt in round 1. Tests whether Deriv's live-quoted payout
at a given barrier implies a probability that differs from the symbol's
actual empirical digit distribution - an edge here needs no directional
prediction at all, just a pricing gap.

RESEARCH_FINDINGS.md section 2 already found R_75's last-digit distribution
indistinguishable from uniform on a chi-square test. This generalizes that
check across every barrier and every Volatility/Jump symbol, and - critically
- against the real quoted payout instead of just distributional uniformity
(a uniform distribution can still be profitably tradable if Deriv's payout
table doesn't fully price it in, and a non-uniform one can still be
unprofitable if the payout table already prices the skew in).
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from deriv.symbols import BULL_BEAR, JUMP, VOLATILITY
from research.engine.context import MarketContext
from research.hypotheses.base import EvaluationInput, HypothesisFamily, HypothesisSpec
from research.hypotheses.direction_regime import _trailing_percentile_rank
from research.stats.payout import breakeven_win_rate

# Decimal precision is NOT assumed here - it's detected empirically per symbol from raw
# tick data (deriv/precision.py, wired in via context.pip_decimals) and this family bails
# out (insufficient_data) if detection failed. A hardcoded guess across all Volatility/Jump
# symbols was tried first and was wrong for 3 of 5 symbols (R_10, R_25, R_100) - confirmed
# only for R_75 in RESEARCH_FINDINGS.md, and a wrong guess doesn't error, it silently reads
# floating-point noise beyond the real precision as if it were a genuine digit.
# Includes volatility_1s (1HZ*V) - confirmed live via contracts_for to support DIGIT*
# contracts identically to standard Volatility indices, never tested before. Precision
# is still detected per-symbol (see comment above), not assumed for these either.
DEFAULT_SYMBOLS = [s.code for s in VOLATILITY + JUMP if s.family in ("volatility", "volatility_1s", "jump")]


def _last_digit(prices: pd.Series, decimals: int) -> np.ndarray:
    scaled = np.round(prices.to_numpy(dtype=float) * (10**decimals)).astype(np.int64)
    return scaled % 10


class DigitOverUnderFamily(HypothesisFamily):
    name = "pricing_mispricing_digit_over_under"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in DEFAULT_SYMBOLS] or DEFAULT_SYMBOLS
        for symbol in target_symbols:
            for barrier in range(0, 9):  # barrier=9 implies 0% win prob by construction, never offered
                yield HypothesisSpec(
                    family=self.name,
                    symbol=symbol,
                    contract_type="DIGITOVER",
                    params={"barrier": barrier},
                    description=f"{symbol} DIGITOVER barrier={barrier}: quoted payout vs empirical P(digit>{barrier})",
                )
            for barrier in range(1, 10):  # barrier=0 implies 0% win prob by construction, never offered
                yield HypothesisSpec(
                    family=self.name,
                    symbol=symbol,
                    contract_type="DIGITUNDER",
                    params={"barrier": barrier},
                    description=f"{symbol} DIGITUNDER barrier={barrier}: quoted payout vs empirical P(digit<{barrier})",
                )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.ticks

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or window.empty or context.digit_payouts is None or context.pip_decimals is None:
            return None
        barrier = spec.params["barrier"]
        payout = context.digit_payouts.get(spec.contract_type, {}).get(str(barrier))
        if payout is None:
            return None
        digits = _last_digit(window["price"], context.pip_decimals)
        outcomes = (digits > barrier).astype(float) if spec.contract_type == "DIGITOVER" else (digits < barrier).astype(float)
        stake = context.digit_payouts.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(outcomes=outcomes, breakeven=breakeven, extra={"barrier": barrier, "payout": payout, "stake": stake})


class DigitMatchDifferFamily(HypothesisFamily):
    name = "pricing_mispricing_digit_match_differ"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in DEFAULT_SYMBOLS] or DEFAULT_SYMBOLS
        for symbol in target_symbols:
            for digit in range(0, 10):
                yield HypothesisSpec(
                    family=self.name,
                    symbol=symbol,
                    contract_type="DIGITDIFF",  # DIGITMATCH is the same edge mirrored (~90% win rate, tiny payout) - DIFF is the more plausible mispricing candidate
                    params={"digit": digit},
                    description=f"{symbol} DIGITDIFF digit={digit}: quoted payout vs empirical P(digit!={digit})",
                )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.ticks

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or window.empty or context.digit_payouts is None or context.pip_decimals is None:
            return None
        digit = spec.params["digit"]
        payout = context.digit_payouts.get(spec.contract_type, {}).get(str(digit))
        if payout is None:
            return None
        digits = _last_digit(window["price"], context.pip_decimals)
        outcomes = (digits != digit).astype(float)
        stake = context.digit_payouts.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(outcomes=outcomes, breakeven=breakeven, extra={"digit": digit, "payout": payout, "stake": stake})


# Confirmed live via contracts_for: Volatility (including 1-second variants), and
# Bull/Bear symbols offer HIGHER/LOWER; Jump indices and Boom/Crash/Step/Range Break do not
# (see deriv/symbols.py notes).
HIGHER_LOWER_SYMBOLS = [s.code for s in VOLATILITY + BULL_BEAR if s.family in ("volatility", "volatility_1s", "bull_bear")]
PIP_OFFSETS = (10, 25, 50, 100)
# Confirmed live: Deriv rejects HIGHER/LOWER tick-count contracts outside 5-10 ticks
# ("Number of ticks must be between 5 and 10") - a 20-tick attempt errors, not just
# returns a wide payout, so it's excluded here rather than generated and left to
# permanently fail as insufficient_data.
DURATIONS_TICKS = (5, 10)


class HigherLowerMispricingFamily(HypothesisFamily):
    """Higher/Lower barrier mispricing: does Deriv's quoted payout at a given
    pip-offset/duration imply a probability that differs from the symbol's actual
    empirical terminal-price distribution at that horizon? Extends the digit-pricing
    check (same underlying idea - price against real payout, not a proxy) to a
    price-level barrier instead of a last-digit condition.

    Uses a single point-in-time payout snapshot as the breakeven reference for every
    historical entry point evaluated (documented in deriv/payouts.py) - a real,
    disclosed simplification, not a hidden one.
    """

    name = "pricing_mispricing_higher_lower"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in HIGHER_LOWER_SYMBOLS] or HIGHER_LOWER_SYMBOLS
        for symbol in target_symbols:
            for duration in DURATIONS_TICKS:
                for offset_pips in PIP_OFFSETS:
                    for contract_type in ("HIGHER", "LOWER"):
                        yield HypothesisSpec(
                            family=self.name,
                            symbol=symbol,
                            contract_type=contract_type,
                            params={"duration_ticks": duration, "offset_pips": offset_pips},
                            description=(
                                f"{symbol} {contract_type} offset={offset_pips}pips duration={duration}t: "
                                f"quoted payout vs empirical terminal-price probability"
                            ),
                        )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.ticks

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or window.empty or context.pip_decimals is None:
            return None
        duration = spec.params["duration_ticks"]
        offset_pips = spec.params["offset_pips"]
        hl = context.higher_lower(duration, "t")
        if hl is None:
            return None
        payout = hl.get(spec.contract_type, {}).get(str(offset_pips))
        if payout is None:
            return None

        prices = window["price"].to_numpy(dtype=float)
        if len(prices) <= duration:
            return None
        # Non-overlapping, sequential entries only (stride = duration). Using every tick as
        # a new entry point would make consecutive "trades" share almost their entire price
        # path for a 5-20 tick duration - classic overlapping-window bias, understating real
        # variance and able to manufacture significance out of pure autocorrelation.
        entry_idx = np.arange(0, len(prices) - duration, duration)
        entry = prices[entry_idx]
        terminal = prices[entry_idx + duration]
        pip_size = 10**-context.pip_decimals
        barrier_offset = offset_pips * pip_size

        if spec.contract_type == "HIGHER":
            outcomes = (terminal > entry + barrier_offset).astype(float)
        else:
            outcomes = (terminal < entry - barrier_offset).astype(float)

        stake = hl.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(outcomes=outcomes, breakeven=breakeven, extra={"offset_pips": offset_pips, "duration_ticks": duration, "payout": payout, "stake": stake})


REGIME_VOL_LOOKBACK_TICKS = 50
REGIME_TRAILING_WINDOW_TICKS = 500
REGIME_MIN_ROWS = REGIME_TRAILING_WINDOW_TICKS + REGIME_VOL_LOOKBACK_TICKS + 500


class RegimeConditionedHigherLowerFamily(HypothesisFamily):
    """Higher/Lower barrier mispricing, conditioned on tick-level volatility regime -
    combines two angles tested separately (HigherLowerMispricingFamily's unconditional
    barrier check, and RegimeConditionedDirectionFamily's regime bucketing) that were
    never tried together: does a barrier that's fairly priced *unconditionally* become
    mispriced in a specific volatility regime, even though the average across all
    regimes wasn't?

    Reuses direction_regime.py's trailing-percentile-rank bucketing (same causal-shift
    correctness requirement: regime for the bet made at entry tick t must only use
    information from before t), applied to tick returns instead of candle returns since
    this family operates on tick-level entries.

    Payout is still a single point-in-time snapshot (deriv/payouts.py), same
    simplification as HigherLowerMispricingFamily - Deriv doesn't offer a
    regime-conditioned quote, so there's no live equivalent to fetch per regime.
    """

    name = "pricing_mispricing_regime_higher_lower"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in HIGHER_LOWER_SYMBOLS] or HIGHER_LOWER_SYMBOLS
        for symbol in target_symbols:
            for regime_bucket in ("low", "mid", "high"):
                for duration in DURATIONS_TICKS:
                    for offset_pips in (25, 50):  # trimmed grid - full offset x regime x duration would be 3x larger
                        for contract_type in ("HIGHER", "LOWER"):
                            yield HypothesisSpec(
                                family=self.name,
                                symbol=symbol,
                                contract_type=contract_type,
                                params={"regime_bucket": regime_bucket, "duration_ticks": duration, "offset_pips": offset_pips},
                                description=(
                                    f"{symbol} {contract_type} offset={offset_pips}pips duration={duration}t "
                                    f"when tick-vol regime={regime_bucket}: quoted payout vs conditional empirical probability"
                                ),
                            )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.ticks

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or len(window) < REGIME_MIN_ROWS or context.pip_decimals is None:
            return None
        duration = spec.params["duration_ticks"]
        offset_pips = spec.params["offset_pips"]
        hl = context.higher_lower(duration, "t")
        if hl is None:
            return None
        payout = hl.get(spec.contract_type, {}).get(str(offset_pips))
        if payout is None:
            return None

        df = window.reset_index(drop=True)
        prices = df["price"].to_numpy(dtype=float)

        returns = df["price"].pct_change()
        vol = returns.rolling(REGIME_VOL_LOOKBACK_TICKS).std()
        rank = _trailing_percentile_rank(vol, REGIME_TRAILING_WINDOW_TICKS)
        bucket = pd.cut(rank, bins=[-0.01, 1 / 3, 2 / 3, 1.01], labels=["low", "mid", "high"])
        # regime known BEFORE the entry tick - same causal-shift requirement as direction_regime.py
        bucket_decision = bucket.shift(1)

        if len(prices) <= duration:
            return None
        # base non-overlapping grid (same as HigherLowerMispricingFamily), then filtered down
        # to only the entries whose regime matches - keeps every selected trade independent
        # of its neighbors while still testing the conditional hypothesis.
        entry_idx_all = np.arange(0, len(prices) - duration, duration)
        regime_at_entry = bucket_decision.iloc[entry_idx_all].astype("string")
        # comparison done as a pandas Series (NA-aware) BEFORE converting to numpy - NA
        # entries (ticks too early for the trailing window) compare to pd.NA, not
        # True/False, and a numpy boolean mask containing pd.NA raises "ambiguous truth
        # value" the moment it's used to index - fillna(False) resolves it explicitly.
        keep = (regime_at_entry == spec.params["regime_bucket"]).fillna(False).to_numpy()
        entry_idx = entry_idx_all[keep]
        if len(entry_idx) == 0:
            return None

        entry = prices[entry_idx]
        terminal = prices[entry_idx + duration]
        pip_size = 10**-context.pip_decimals
        barrier_offset = offset_pips * pip_size

        if spec.contract_type == "HIGHER":
            outcomes = (terminal > entry + barrier_offset).astype(float)
        else:
            outcomes = (terminal < entry - barrier_offset).astype(float)

        stake = hl.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(
            outcomes=outcomes,
            breakeven=breakeven,
            extra={"regime_bucket": spec.params["regime_bucket"], "offset_pips": offset_pips, "duration_ticks": duration, "payout": payout, "stake": stake},
        )
