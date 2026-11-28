# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Detects each symbol's real tick-price decimal precision empirically from
cached tick data, rather than assuming a fixed value.

RESEARCH_FINDINGS.md confirmed 4 decimals for R_75 specifically ("pip_size
confirmed live at 4 decimals - do not assume 2, the platform UI truncates
display precision"). That warning was about not under-guessing - but
over-guessing is just as broken: assuming 4 decimals for every
Volatility/Jump symbol turned out to be wrong for R_10 and R_25 (3 decimals)
and R_100 (2 decimals), confirmed empirically once real tick data was
fetched. Extracting a "last digit" beyond a symbol's real precision doesn't
error - it silently reads floating-point representation noise as if it were
a real digit, which can look like a structured pattern until checked against
what the raw data actually supports.
"""

from __future__ import annotations

import numpy as np


def detect_decimals(prices, *, max_decimals: int = 6, tolerance: float = 1e-6) -> int | None:
    """Smallest number of decimal places that exactly reproduces every price in `prices`
    (scaled to an integer within `tolerance`), or None if no value up to max_decimals works.
    """
    arr = np.asarray(prices, dtype=float)
    if len(arr) == 0:
        return None
    for d in range(max_decimals + 1):
        scaled = arr * (10**d)
        if np.max(np.abs(scaled - np.round(scaled))) < tolerance:
            return d
    return None
