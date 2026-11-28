# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Regime-conditioned direction hypothesis family.

RESEARCH_FINDINGS.md section 1 already ruled out *unconditional* direction
prediction (autocorrelation, runs test, streak continuation, mean reversion
after large moves - all coin-flip on R_75 and every other Volatility/Bull-Bear
symbol tested). This tests the conditional version: is next-candle direction
predictable given the *current volatility regime* (and, as a second variant,
a same-direction streak *interacted with* that regime), rather than
unconditionally.

Critical correctness point: the regime bucket for the bet made on candle t
must only use information available before candle t opens. `vol`/`bucket`
are computed causally per-row and then shifted by one candle before being
used as the decision-time regime - using them unshifted would leak candle
t's own return (the very thing being predicted) into its own predictor.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from deriv.symbols import JUMP, VOLATILITY
from research.engine.context import MarketContext
from research.hypotheses.base import EvaluationInput, HypothesisFamily, HypothesisSpec
from research.stats.payout import breakeven_win_rate

# Includes the 1-second Volatility variants (volatility_1s) - confirmed live via
# contracts_for to support the same CALL/PUT/HIGHER/LOWER/DIGIT* contracts as the
# standard ones, and never tested before (different tick-generation rate, ~1s vs ~2s).
DEFAULT_SYMBOLS = [s.code for s in VOLATILITY + JUMP if s.family in ("volatility", "volatility_1s", "jump")]
VOL_LOOKBACK = 20
TRAILING_WINDOW = 200
MIN_ROWS = TRAILING_WINDOW + VOL_LOOKBACK + 100


def _trailing_percentile_rank(vol: pd.Series, trailing_window: int) -> pd.Series:
    def rank_fn(s: pd.Series) -> float:
        if len(s) < 2:
            return np.nan
        return float((s.iloc[:-1] < s.iloc[-1]).mean())

    return vol.rolling(trailing_window).apply(rank_fn, raw=False)


class RegimeConditionedDirectionFamily(HypothesisFamily):
    name = "direction_regime"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        target_symbols = [s for s in symbols if s in DEFAULT_SYMBOLS] or DEFAULT_SYMBOLS
        for symbol in target_symbols:
            for regime_bucket in ("low", "mid", "high"):
                for direction in ("up", "down"):
                    for streak_len in (0, 3, 5):
                        yield HypothesisSpec(
                            family=self.name,
                            symbol=symbol,
                            contract_type="CALL" if direction == "up" else "PUT",
                            params={
                                "regime_bucket": regime_bucket,
                                "direction": direction,
                                "streak_len": streak_len,
                                "vol_lookback": VOL_LOOKBACK,
                                "trailing_window": TRAILING_WINDOW,
                            },
                            description=(
                                f"{symbol}: bet {direction} when trailing-vol regime={regime_bucket}"
                                + (f" and prior {streak_len}-candle streak" if streak_len else "")
                            ),
                        )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.primary_candles

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or len(window) < MIN_ROWS:
            return None
        # 1-minute duration payout, matching this family's 1-minute-candle horizon
        rf = context.rise_fall(1, "m")
        if rf is None or "CALL" not in rf or "PUT" not in rf:
            return None

        df = window.reset_index(drop=True)
        returns = df["close"].pct_change()
        vol = returns.rolling(spec.params["vol_lookback"]).std()
        rank = _trailing_percentile_rank(vol, spec.params["trailing_window"])
        bucket = pd.cut(rank, bins=[-0.01, 1 / 3, 2 / 3, 1.01], labels=["low", "mid", "high"])
        # regime known BEFORE candle t opens - see module docstring
        bucket_decision = bucket.shift(1)

        direction_up = (df["close"] > df["open"]).astype(int)
        streak_len = spec.params["streak_len"]
        signal_mask = bucket_decision.astype("string") == spec.params["regime_bucket"]
        if streak_len > 0:
            prior_direction = direction_up.shift(1)
            streak_ok = pd.Series(True, index=df.index)
            for k in range(2, streak_len + 1):
                streak_ok &= direction_up.shift(k) == prior_direction
            streak_ok &= prior_direction.notna()
            signal_mask &= streak_ok
        signal_mask = signal_mask.fillna(False)

        predicted_up = spec.params["direction"] == "up"
        win = (direction_up == int(predicted_up)).astype(float)
        outcomes = win[signal_mask].to_numpy()
        if len(outcomes) == 0:
            return None

        payout = rf["CALL"] if predicted_up else rf["PUT"]
        stake = rf.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(
            outcomes=outcomes,
            breakeven=breakeven,
            extra={"signals_fired": int(signal_mask.sum()), "payout": payout, "stake": stake},
        )
