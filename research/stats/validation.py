# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Chronological train/validation/holdout split and sample-size gating.

Never shuffle - these are time series, and PROJECT_POSTMORTEM.md's own
lessons (#19: parameter sweep overfitting, #21: per-symbol OOS collapse)
are exactly what a shuffled split would hide.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MIN_SAMPLE_SIZE = 500


@dataclass(frozen=True)
class SplitResult:
    in_sample: pd.DataFrame
    out_of_sample: pd.DataFrame
    holdout: pd.DataFrame


def three_way_split(df: pd.DataFrame, *, in_sample_frac: float = 0.5, out_of_sample_frac: float = 0.3) -> SplitResult:
    """Chronological, non-overlapping split. `df` must already be sorted by time.

    in_sample: used to discover/tune the hypothesis.
    out_of_sample: touched once, to confirm the in-sample result generalizes.
    holdout: touched once, only for hypotheses that already passed both prior stages -
             the final walk-forward check before "candidate" status.
    """
    if not 0 < in_sample_frac < 1 or not 0 < out_of_sample_frac < 1:
        raise ValueError("fractions must be in (0, 1)")
    if in_sample_frac + out_of_sample_frac >= 1:
        raise ValueError("in_sample_frac + out_of_sample_frac must leave room for a holdout slice")
    n = len(df)
    i_end = int(n * in_sample_frac)
    o_end = i_end + int(n * out_of_sample_frac)
    return SplitResult(
        in_sample=df.iloc[:i_end].reset_index(drop=True),
        out_of_sample=df.iloc[i_end:o_end].reset_index(drop=True),
        holdout=df.iloc[o_end:].reset_index(drop=True),
    )


def meets_min_sample(n: int, minimum: int = MIN_SAMPLE_SIZE) -> bool:
    return n >= minimum
