"""Payout-aware breakeven/EV math for binary (win-all-stake-or-lose-all-stake)
contracts: Rise/Fall, Higher/Lower, Touch/No-Touch, Digits.

Always computed from a real quoted `payout`/`ask_price` (from `proposal` or
`contracts_for`), never assumed to be 50% (PROJECT_POSTMORTEM.md Checklist B
#3). Accumulators and Multipliers do NOT fit this model - they need the
survival/EV-simulation methodology already validated in RESEARCH_FINDINGS.md
section 4 (ticks_stayed_in-based EV, real stop-out mechanics), not this module.
"""

from __future__ import annotations


def breakeven_win_rate(stake: float, payout: float) -> float:
    """Win rate at which EV is exactly zero for a binary all-or-nothing contract."""
    if stake <= 0:
        raise ValueError("stake must be positive")
    if payout <= 0:
        raise ValueError("payout must be positive")
    return stake / payout


def ev_per_stake(win_rate: float, stake: float, payout: float) -> float:
    """Expected value per unit staked, as a fraction (0.05 == +5% EV per trade)."""
    if not 0.0 <= win_rate <= 1.0:
        raise ValueError("win_rate must be in [0, 1]")
    breakeven = breakeven_win_rate(stake, payout)
    return win_rate / breakeven - 1.0


def edge(win_rate: float, stake: float, payout: float) -> float:
    """Win rate minus the breakeven win rate. Positive means a real edge, before costs/slippage."""
    return win_rate - breakeven_win_rate(stake, payout)
