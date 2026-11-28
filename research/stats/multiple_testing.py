# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Multiple-testing correction applied over the *cumulative* set of every
hypothesis test ever run (from the ledger), not per-batch.

This exists specifically to prevent the failure mode PROJECT_POSTMORTEM.md
Checklist B #2 describes: run enough hypotheses and something clears a raw
p<0.05 bar by chance alone. Correction must scale with total tests run
across the whole project's lifetime, not reset every batch - a caller who
passes only the current batch's p-values instead of the full ledger's
defeats the entire point of this module.
"""

from __future__ import annotations

import numpy as np


def bonferroni_alpha(num_tests: int, family_alpha: float = 0.05) -> float:
    """Per-test significance threshold under Bonferroni correction. Strict but simple."""
    if num_tests <= 0:
        raise ValueError("num_tests must be positive")
    return family_alpha / num_tests


def benjamini_hochberg(p_values: list[float], fdr: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR control. Returns a same-length list of booleans:
    True where that p-value survives correction at the given false-discovery rate.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    thresholds = (np.arange(1, m + 1) / m) * fdr
    passed = ranked <= thresholds
    result = np.zeros(m, dtype=bool)
    if passed.any():
        cutoff_rank = int(np.max(np.where(passed)[0]))
        result[order[: cutoff_rank + 1]] = True
    return result.tolist()
