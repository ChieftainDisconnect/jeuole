# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Runs one hypothesis instance through the generic in-sample -> out-of-sample
-> holdout pipeline. Every family goes through the exact same gauntlet here -
a family cannot skip a validation stage by construction.

The in-sample/OOS "pass" gates below use a fixed raw alpha (0.05) purely to
decide whether a hypothesis is worth spending compute on the next stage -
that is NOT the same as being declared a real edge. The authoritative,
cumulative-multiple-testing-corrected verdict is computed later by
research/engine/ranker.py over the whole ledger, and can promote or demote
entries as more tests accumulate (see research/stats/multiple_testing.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.engine.context import MarketContext
from research.hypotheses.base import HypothesisFamily, HypothesisSpec
from research.stats import significance, validation

RAW_ALPHA = 0.05


@dataclass
class StageResult:
    n: int
    win_rate: float
    breakeven: float
    edge: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    extra: dict


@dataclass
class RunResult:
    spec: HypothesisSpec
    in_sample: StageResult | None
    out_of_sample: StageResult | None
    holdout: StageResult | None
    verdict: str  # insufficient_data | rejected_in_sample | rejected_oos | rejected_holdout | provisional_pass


def _score(outcomes: np.ndarray, breakeven: float, extra: dict) -> StageResult | None:
    n = len(outcomes)
    if not validation.meets_min_sample(n):
        return None
    win_rate = float(np.mean(outcomes))
    successes = int(np.sum(outcomes))
    z, p_value = significance.z_test_proportion(successes, n, p0=breakeven)
    ci_lower, ci_upper = significance.bootstrap_ci_edge(outcomes, breakeven, n_boot=2000)
    return StageResult(
        n=n,
        win_rate=win_rate,
        breakeven=breakeven,
        edge=win_rate - breakeven,
        z=z,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        extra=extra,
    )


def _raw_pass(stage: StageResult | None) -> bool:
    return stage is not None and stage.p_value < RAW_ALPHA and stage.ci_lower > 0


def run_hypothesis(
    family: HypothesisFamily,
    spec: HypothesisSpec,
    context: MarketContext,
    *,
    in_sample_frac: float = 0.5,
    out_of_sample_frac: float = 0.3,
) -> RunResult:
    full_df = family.data_for_split(spec, context)
    if full_df is None or full_df.empty:
        return RunResult(spec, None, None, None, "insufficient_data")

    split = validation.three_way_split(full_df, in_sample_frac=in_sample_frac, out_of_sample_frac=out_of_sample_frac)

    is_eval = family.evaluate(spec, split.in_sample, context)
    if is_eval is None:
        return RunResult(spec, None, None, None, "insufficient_data")
    is_stage = _score(is_eval.outcomes, is_eval.breakeven, is_eval.extra)
    if is_stage is None:
        return RunResult(spec, None, None, None, "insufficient_data")
    if not _raw_pass(is_stage):
        return RunResult(spec, is_stage, None, None, "rejected_in_sample")

    oos_eval = family.evaluate(spec, split.out_of_sample, context)
    if oos_eval is None:
        return RunResult(spec, is_stage, None, None, "insufficient_data")
    oos_stage = _score(oos_eval.outcomes, oos_eval.breakeven, oos_eval.extra)
    if oos_stage is None:
        return RunResult(spec, is_stage, None, None, "insufficient_data")
    if not _raw_pass(oos_stage):
        return RunResult(spec, is_stage, oos_stage, None, "rejected_oos")

    ho_eval = family.evaluate(spec, split.holdout, context)
    if ho_eval is None:
        return RunResult(spec, is_stage, oos_stage, None, "insufficient_data")
    ho_stage = _score(ho_eval.outcomes, ho_eval.breakeven, ho_eval.extra)
    if ho_stage is None:
        return RunResult(spec, is_stage, oos_stage, None, "insufficient_data")
    if not _raw_pass(ho_stage):
        return RunResult(spec, is_stage, oos_stage, ho_stage, "rejected_holdout")

    return RunResult(spec, is_stage, oos_stage, ho_stage, "provisional_pass")
