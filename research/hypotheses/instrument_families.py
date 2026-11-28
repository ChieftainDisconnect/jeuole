# free signals: https://194-242-56-10.sslip.io/m/gh
"""Untested-instrument-family hypothesis family.

1. Step Index / Range Break: never checked at all in the prior research
   phase. Same streak-continuation/reversal battery that ruled out
   unconditional direction on Volatility indices (section 1), applied here
   for the first time.

2. BoomCrashHazardAccumulatorFamily below is RETIRED - not registered in
   research/hypotheses/registry.py, kept only as a documented negative
   result. What happened: a live batch run produced edges up to +61% on
   "enter only 41+ ticks after the last detected spike", which looked like
   exactly the kind of real, professional-grade edge this project is
   searching for. It wasn't. The class approximated an Accumulator "breach"
   as a tick-to-tick |return| exceeding 5x the trailing median move - a live
   `proposal` call for the real contract (`barrier_spot_distance` ~0.03-0.04,
   `tick_size_barrier_percentage` ~0.0002-0.0003%) showed the real knockout
   barrier is far tighter than that, breached by ordinary tick-to-tick
   movement, not rare extreme moves. The proxy's "spike" fired 29 times in
   21,600 ticks; the real barrier's implied breach rate is far higher (real
   `ticks_stayed_in` samples average ~60 ticks survived, not ~750). The
   inflated "edge" was the gap between those two breach rates, not a market
   inefficiency - and it directly contradicted RESEARCH_FINDINGS.md section
   4's own finding (negative EV at every real config tested), which should
   have been the first red flag.

   The real fix isn't available: Deriv's `proposal` response for ACCU
   includes real `ticks_stayed_in` empirical survival data, but it's a fixed
   100-sample array per (symbol, growth_rate) - confirmed identical across
   repeated calls, not something more requests can grow - well under the
   500-per-stage minimum this project's statistical pipeline requires before
   it will render any verdict. There's no honest way to condition those 100
   samples on a "time since last spike" bucket either, since they aren't
   timestamped to real historical entry points. Boom/Crash Accumulator EV
   remains an open question this project's methodology cannot rigorously
   answer with the data Deriv exposes - which is itself the same conclusion
   RESEARCH_FINDINGS.md section 4 already reached from the same 100-sample
   limitation, now confirmed a second way.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from deriv.symbols import BOOM_CRASH, RANGE_BREAK, STEP, supports_rise_fall
from research.engine.context import MarketContext
from research.hypotheses.base import EvaluationInput, HypothesisFamily, HypothesisSpec
from research.stats.payout import breakeven_win_rate

# Range Break (RB100/RB200) filtered out by supports_rise_fall(): confirmed live via
# contracts_for that they offer only MULTUP/MULTDOWN, no CALL/PUT - same Boom/Crash-style
# restriction, discovered the same way (a live contracts_for check, not assumed). A
# Rise/Fall-based direction hypothesis on these symbols can never resolve to anything but
# insufficient_data, so generating it just wastes batch slots. Multiplier-based EV
# analysis (mirroring RESEARCH_FINDINGS.md section 4's Boom/Crash Multiplier check) is
# the honest way to test Range Break - not yet implemented here.
DIRECTION_SYMBOLS = [s.code for s in STEP + RANGE_BREAK if supports_rise_fall(s.code)]
HAZARD_SYMBOLS = [s.code for s in BOOM_CRASH]

MIN_ROWS = 500
STREAK_LENGTHS = (1, 2, 3, 5, 7)

SPIKE_THRESHOLD_MULTIPLE = 5.0
SPIKE_TRAILING_WINDOW = 500
HAZARD_BUCKET_EDGES = [0, 5, 15, 40, np.inf]
HAZARD_BUCKET_LABELS = ["1-5", "6-15", "16-40", "41+"]
GROWTH_RATES = (0.01, 0.05)
CASH_OUT_TICKS = (5, 20)


class StepRangeBreakDirectionFamily(HypothesisFamily):
    """Streak continuation/reversal on Step Index candles - never tested before.
    Range Break symbols are excluded; see DIRECTION_SYMBOLS above for why."""

    name = "instrument_step_range_break_direction"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in DIRECTION_SYMBOLS] or DIRECTION_SYMBOLS
        for symbol in target_symbols:
            for streak_len in STREAK_LENGTHS:
                for mode in ("continue", "reverse"):
                    yield HypothesisSpec(
                        family=self.name,
                        symbol=symbol,
                        contract_type="CALL/PUT",
                        params={"streak_len": streak_len, "mode": mode},
                        description=f"{symbol}: after a {streak_len}-candle streak, bet it will {mode}",
                    )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.primary_candles

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or len(window) < MIN_ROWS:
            return None
        rf = context.rise_fall(1, "m")
        if rf is None or "CALL" not in rf or "PUT" not in rf:
            return None

        df = window.reset_index(drop=True)
        direction_up = (df["close"] > df["open"]).astype(int)
        streak_len = spec.params["streak_len"]
        prior_direction = direction_up.shift(1)
        streak_ok = prior_direction.notna()
        for k in range(2, streak_len + 1):
            streak_ok &= direction_up.shift(k) == prior_direction
        signal_mask = streak_ok.fillna(False)

        predicted = prior_direction if spec.params["mode"] == "continue" else (1 - prior_direction)
        win = (direction_up == predicted).astype(float)
        outcomes = win[signal_mask].to_numpy()
        if len(outcomes) == 0:
            return None

        predicted_up_share = float(predicted[signal_mask].mean())
        payout = rf["CALL"] if predicted_up_share >= 0.5 else rf["PUT"]
        stake = rf.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(outcomes=outcomes, breakeven=breakeven, extra={"payout": payout, "stake": stake})


def _detect_spikes(prices: pd.Series) -> pd.Series:
    returns = prices.pct_change().abs()
    trailing_median = returns.rolling(SPIKE_TRAILING_WINDOW, min_periods=50).median().shift(1)
    return (returns > trailing_median * SPIKE_THRESHOLD_MULTIPLE).fillna(False)


def _ticks_since_last_spike(spikes: pd.Series) -> np.ndarray:
    spike_positions = np.flatnonzero(spikes.to_numpy())
    positions = np.arange(len(spikes))
    if len(spike_positions) == 0:
        return np.full(len(spikes), np.nan)
    insertion_point = np.searchsorted(spike_positions, positions, side="left")
    has_prior = insertion_point > 0
    last_spike_pos = np.where(has_prior, spike_positions[np.clip(insertion_point - 1, 0, None)], -1)
    return np.where(has_prior, positions - last_spike_pos, np.nan)


class BoomCrashHazardAccumulatorFamily(HypothesisFamily):
    """Hazard-rate-conditioned Accumulator entries on Boom/Crash symbols (see module docstring for the approximation)."""

    name = "instrument_boom_crash_hazard_accumulator"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in HAZARD_SYMBOLS] or HAZARD_SYMBOLS
        for symbol in target_symbols:
            for bucket in HAZARD_BUCKET_LABELS:
                for growth_rate in GROWTH_RATES:
                    for k in CASH_OUT_TICKS:
                        yield HypothesisSpec(
                            family=self.name,
                            symbol=symbol,
                            contract_type="ACCU",
                            params={"hazard_bucket": bucket, "growth_rate": growth_rate, "cash_out_ticks": k},
                            description=(
                                f"{symbol}: enter Accumulator only when ticks-since-last-spike in {bucket}, "
                                f"growth={growth_rate:.0%}, cash out at {k} ticks"
                            ),
                        )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.ticks

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or len(window) < MIN_ROWS:
            return None
        df = window.reset_index(drop=True)
        spikes = _detect_spikes(df["price"])
        since = _ticks_since_last_spike(spikes)
        bucket = pd.cut(since, bins=HAZARD_BUCKET_EDGES, labels=HAZARD_BUCKET_LABELS)

        k = spec.params["cash_out_ticks"]
        spikes_float = spikes.astype(float)
        forward_breach = spikes_float.rolling(k).max().shift(-k)

        signal_mask = (bucket.astype("string") == spec.params["hazard_bucket"]) & forward_breach.notna()
        signal_mask = signal_mask.fillna(False)
        if signal_mask.sum() == 0:
            return None

        survived = (forward_breach[signal_mask] < 0.5).astype(float)
        outcomes = survived.to_numpy()

        growth_rate = spec.params["growth_rate"]
        payout = (1.0 + growth_rate) ** k
        breakeven = breakeven_win_rate(stake=1.0, payout=payout)
        return EvaluationInput(
            outcomes=outcomes,
            breakeven=breakeven,
            extra={"payout": payout, "signals_fired": int(signal_mask.sum())},
        )
