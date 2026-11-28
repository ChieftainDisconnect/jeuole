# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""End-to-end tests of the engine pipeline (runner -> ledger -> ranker) using
synthetic hypothesis families with deliberately known, hand-computable
outcomes - no live API or real market data involved. This is what proves the
statistical gauntlet actually rejects a no-edge hypothesis and accepts a
real one, rather than just unit-testing each stats function in isolation.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
import pytest

from research.engine import generator, ledger
from research.engine.context import MarketContext
from research.engine.ranker import rank_candidates
from research.engine.runner import run_hypothesis
from research.hypotheses.base import EvaluationInput, HypothesisFamily, HypothesisSpec


def _empty_context(symbol: str = "TEST") -> MarketContext:
    return MarketContext(
        primary_symbol=symbol,
        primary_candles=None,
        ticks=None,
        pip_decimals=None,
        digit_payouts=None,
        contracts_for=None,
        rise_fall_payouts={},
    )


class FixedOutcomeFamily(HypothesisFamily):
    """A synthetic family whose win/loss outcomes are an exact repeating pattern -
    fully deterministic, so the resulting win rate is hand-computable, not a
    statistical approximation that could flake between test runs.
    """

    name = "test_fixed_outcome"

    def __init__(self, pattern: list[int], breakeven: float = 0.5, n_rows: int = 6000, symbol: str = "TEST"):
        self.pattern = pattern
        self.breakeven = breakeven
        self.n_rows = n_rows
        self.symbol = symbol

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        yield HypothesisSpec(
            family=self.name,
            symbol=self.symbol,
            contract_type="TEST",
            params={"pattern": self.pattern, "breakeven": self.breakeven},
            description="synthetic fixed-pattern hypothesis",
        )

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        return pd.DataFrame({"x": range(self.n_rows)})

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        if window is None or len(window) == 0:
            return None
        n = len(window)
        reps = n // len(self.pattern) + 1
        outcomes = np.array((self.pattern * reps)[:n], dtype=float)
        return EvaluationInput(outcomes=outcomes, breakeven=self.breakeven)


def test_runner_rejects_a_hand_verified_no_edge_hypothesis():
    # pattern [1,0] repeating -> exactly 50% win rate against breakeven 0.5 -> z=0, p=1.0 exactly
    family = FixedOutcomeFamily(pattern=[1, 0], breakeven=0.5, n_rows=6000)
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context())
    assert result.verdict == "rejected_in_sample"
    assert result.in_sample is not None
    assert result.in_sample.p_value == pytest.approx(1.0, abs=1e-9)
    assert result.in_sample.edge == pytest.approx(0.0, abs=1e-9)


def test_runner_accepts_a_hand_verified_real_edge_through_all_three_stages():
    # pattern of six 1s then four 0s repeating -> exactly 60% win rate against breakeven 0.5
    family = FixedOutcomeFamily(pattern=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], breakeven=0.5, n_rows=6000)
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context())
    assert result.verdict == "provisional_pass"
    assert result.in_sample.edge == pytest.approx(0.1, abs=1e-9)
    assert result.out_of_sample.edge == pytest.approx(0.1, abs=1e-9)
    assert result.holdout.edge == pytest.approx(0.1, abs=1e-9)
    assert result.holdout.ci_lower > 0


def test_runner_insufficient_data_below_min_sample():
    family = FixedOutcomeFamily(pattern=[1, 0], breakeven=0.5, n_rows=100)  # far below MIN_SAMPLE_SIZE after split
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context())
    assert result.verdict == "insufficient_data"


def test_ledger_and_ranker_recognize_a_real_edge(tmp_path):
    conn = ledger.connect(tmp_path / "ledger.db")
    family = FixedOutcomeFamily(pattern=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], breakeven=0.5, n_rows=6000, symbol="TEST_EDGE")
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context("TEST_EDGE"))
    ledger.record(conn, result)

    assert ledger.count(conn) == 1
    candidates = rank_candidates(conn)
    assert len(candidates) == 1
    assert candidates[0].symbol == "TEST_EDGE"
    assert candidates[0].ho_ci_lower > 0


def test_ledger_and_ranker_reject_a_no_edge_hypothesis(tmp_path):
    conn = ledger.connect(tmp_path / "ledger.db")
    family = FixedOutcomeFamily(pattern=[1, 0], breakeven=0.5, n_rows=6000, symbol="TEST_NULL")
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context("TEST_NULL"))
    ledger.record(conn, result)

    assert ledger.count(conn) == 1
    candidates = rank_candidates(conn)
    assert candidates == []


def test_generator_does_not_permanently_skip_insufficient_data_results(tmp_path):
    # a hypothesis that fails only because the cache didn't have enough data yet must stay
    # retryable once more data is fetched - it must NOT be treated as permanently "tested".
    conn = ledger.connect(tmp_path / "ledger.db")
    family = FixedOutcomeFamily(pattern=[1, 0], breakeven=0.5, n_rows=100, symbol="TEST_SPARSE")  # too small -> insufficient_data
    spec = next(family.generate([]))
    result = run_hypothesis(family, spec, _empty_context("TEST_SPARSE"))
    assert result.verdict == "insufficient_data"
    ledger.record(conn, result)

    generator.FAMILIES.clear()
    generator.register(family)
    try:
        batch = generator.next_batch(["TEST_SPARSE"], 5, conn)
        assert len(batch) == 1  # still proposed again, not skipped
    finally:
        generator.FAMILIES.clear()


def test_generator_deprioritizes_insufficient_data_retries_behind_fresh_specs(tmp_path):
    # a spec that's deterministically starved of data (real example hit in practice: a
    # Boom/Crash hazard bucket too rare in a single day of tick history) must not occupy
    # the same early queue slot forever and crowd out the family's untried specs.
    conn = ledger.connect(tmp_path / "ledger.db")
    generator.FAMILIES.clear()

    class StuckFirstSpecFamily(HypothesisFamily):
        name = "test_stuck_first"

        def generate(self, symbols):
            for i in range(3):
                yield HypothesisSpec(self.name, "TEST", "TEST", {"i": i}, f"spec {i}")

        def data_for_split(self, spec, context):
            # spec 0 never has enough rows to evaluate; specs 1 and 2 always do
            return pd.DataFrame({"x": range(100 if spec.params["i"] == 0 else 6000)})

        def evaluate(self, spec, window, context):
            n = len(window)
            return EvaluationInput(outcomes=np.array(([1, 0] * (n // 2 + 1))[:n], dtype=float), breakeven=0.5)

    family = StuckFirstSpecFamily()
    generator.register(family)
    try:
        # first call: only spec 0 has been generated/tested so far - propose it, it fails
        batch1 = generator.next_batch(["TEST"], 1, conn)
        assert batch1[0][1].params == {"i": 0}
        result = run_hypothesis(family, batch1[0][1], _empty_context())
        assert result.verdict == "insufficient_data"
        ledger.record(conn, result)

        # second call: spec 0 is retryable but must not block spec 1/2, which are fresh
        batch2 = generator.next_batch(["TEST"], 1, conn)
        assert batch2[0][1].params == {"i": 1}
    finally:
        generator.FAMILIES.clear()


def test_generator_dedups_already_tested_signatures_and_round_robins(tmp_path):
    conn = ledger.connect(tmp_path / "ledger.db")
    generator.FAMILIES.clear()

    # data_for_split/evaluate deliberately produce a real (no-edge) verdict, not
    # insufficient_data - insufficient_data results stay retryable by design
    # (see test_generator_does_not_permanently_skip_insufficient_data_results),
    # so this test needs a real verdict to exercise the "already tested" dedup path.
    class ThreeSpecFamily(HypothesisFamily):
        name = "test_three"

        def generate(self, symbols):
            for i in range(3):
                yield HypothesisSpec(self.name, "TEST", "TEST", {"i": i}, f"spec {i}")

        def data_for_split(self, spec, context):
            return pd.DataFrame({"x": range(6000)})

        def evaluate(self, spec, window, context):
            n = len(window)
            return EvaluationInput(outcomes=np.array(([1, 0] * (n // 2 + 1))[:n], dtype=float), breakeven=0.5)

    class TwoSpecFamily(HypothesisFamily):
        name = "test_two"

        def generate(self, symbols):
            for i in range(2):
                yield HypothesisSpec(self.name, "TEST", "TEST", {"i": i}, f"spec {i}")

        def data_for_split(self, spec, context):
            return pd.DataFrame({"x": range(6000)})

        def evaluate(self, spec, window, context):
            n = len(window)
            return EvaluationInput(outcomes=np.array(([1, 0] * (n // 2 + 1))[:n], dtype=float), breakeven=0.5)

    fam3, fam2 = ThreeSpecFamily(), TwoSpecFamily()
    generator.register(fam3)
    generator.register(fam2)
    try:
        batch = generator.next_batch(["TEST"], 5, conn)
        assert len(batch) == 5

        # round-robin, hand-traced: families sorted ("test_three" < "test_two"), each batch
        # step takes one spec from the front queue and re-queues it at the back if specs remain ->
        # three(3) two(2) -> three, two, three, two, three (three's last spec has no partner left)
        family_sequence = [fam.name for fam, _ in batch]
        assert family_sequence == ["test_three", "test_two", "test_three", "test_two", "test_three"]

        # mark everything in this batch as tested
        for family, spec in batch:
            result = run_hypothesis(family, spec, _empty_context())
            ledger.record(conn, result)

        # nothing left to propose
        batch2 = generator.next_batch(["TEST"], 5, conn)
        assert batch2 == []
    finally:
        generator.FAMILIES.clear()
