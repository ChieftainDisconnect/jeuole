# free signals: https://194-242-56-10.sslip.io/m/gh
"""Cross-symbol / microstructure hypothesis family.

Deriv states synthetic indices are generated independently, but that's an
empirical claim worth testing rather than trusting - especially for symbols
Deriv itself groups as related (the Volatility family sharing a generation
mechanism at different volatility constants, or Boom/Crash pairs). This
family tests whether one symbol's recent move predicts *another* symbol's
near-term direction, scored as an actual Rise/Fall bet on the second symbol
(not just a correlation p-value) - per PROJECT_POSTMORTEM.md Checklist B #6,
score against what actually determines payout.

Correctness point mirrored from direction_regime.py: the signal (symbol A's
direction over the candle ending at t) is only used to predict symbol B's
*future* candle at t+lag with lag >= 1, so the signal is always fully
resolved before the bet's outcome is.
"""

from __future__ import annotations

from itertools import permutations
from typing import Iterator

import pandas as pd

from deriv.symbols import supports_rise_fall, symbols_in_family
from research.engine.context import MarketContext
from research.hypotheses.base import EvaluationInput, HypothesisFamily, HypothesisSpec
from research.stats.payout import breakeven_win_rate

MIN_ROWS = 500
LAGS = (1, 2, 3)


def _related_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for family in ("volatility", "volatility_1s", "jump", "boom_crash", "bull_bear"):
        codes = [s.code for s in symbols_in_family(family)]
        pairs.extend(permutations(codes, 2))  # both directions - lead-lag isn't symmetric
    # the leader is just a signal source (its own direction is read off candle data), but
    # the follower is what gets bet on via Rise/Fall - if it doesn't support that contract
    # (e.g. Boom/Crash: ACCU/MULT only, confirmed live), the hypothesis can never resolve.
    # This currently drops all-Boom/Crash pairs entirely, since within-family pairing means
    # both sides share the same restriction - cross-family leader/follower pairs (e.g. does
    # BOOM1000 predict R_75?) aren't generated yet, a gap for a future round.
    return [(leader, follower) for leader, follower in pairs if supports_rise_fall(follower)]


class CrossSymbolLeadLagFamily(HypothesisFamily):
    name = "microstructure_cross_symbol_lead_lag"

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        symbol_set = set(symbols)
        for leader, follower in _related_pairs():
            if leader not in symbol_set or follower not in symbol_set:
                continue
            for lag in LAGS:
                for alignment in ("same", "opposite"):
                    yield HypothesisSpec(
                        family=self.name,
                        symbol=leader,
                        contract_type="CALL/PUT",
                        params={"secondary_symbol": follower, "lag": lag, "direction_alignment": alignment},
                        description=(
                            f"{leader} candle direction predicts {follower} direction {lag} candle(s) later "
                            f"({alignment} sign)"
                        ),
                    )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return context.primary_candles

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        secondary_symbol = spec.params["secondary_symbol"]
        secondary_df = context.all_candles.get(secondary_symbol)
        if window is None or secondary_df is None:
            return None

        merged = pd.merge(
            window[["epoch", "open", "close"]],
            secondary_df[["epoch", "open", "close"]],
            on="epoch",
            suffixes=("_a", "_b"),
        ).sort_values("epoch").reset_index(drop=True)
        if len(merged) < MIN_ROWS:
            return None

        a_up = (merged["close_a"] > merged["open_a"]).astype(int)
        b_up = (merged["close_b"] > merged["open_b"]).astype(int)

        lag = spec.params["lag"]
        b_up_future = b_up.shift(-lag)
        predicted = a_up if spec.params["direction_alignment"] == "same" else 1 - a_up
        valid = b_up_future.notna()
        win = (b_up_future == predicted).astype(float)
        outcomes = win[valid].to_numpy()
        if len(outcomes) == 0:
            return None

        rf = context.rise_fall_for(secondary_symbol, 1, "m")
        if rf is None or "CALL" not in rf or "PUT" not in rf:
            return None
        predicted_up_share = float(predicted[valid].mean())
        # mixed prediction direction across the window - use the majority side's payout as the
        # representative breakeven (both CALL/PUT payouts are typically close for short-duration Rise/Fall)
        payout = rf["CALL"] if predicted_up_share >= 0.5 else rf["PUT"]
        stake = rf.get("_stake", 1.0)
        breakeven = breakeven_win_rate(stake, payout)
        return EvaluationInput(
            outcomes=outcomes,
            breakeven=breakeven,
            extra={"secondary_symbol": secondary_symbol, "lag": lag, "payout": payout, "stake": stake},
        )
