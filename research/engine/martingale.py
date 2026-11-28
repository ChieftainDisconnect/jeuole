"""Martingale staking simulation against a real historical outcome sequence.

Martingale does not create edge - it reshapes risk: many small wins
punctuated by rare, catastrophic losses that can exceed the entire account
balance. Reporting only win rate and average profit would describe a
Martingale sequence's good stretches and hide its bad ones - this module
always computes and returns the ruin risk (how often, and how fast, a
bounded account gets wiped out) alongside the win-rate numbers, not as an
afterthought.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MartingaleResult:
    n_trades: int
    win_rate: float
    max_consecutive_losses: int
    max_consecutive_wins: int
    max_stake_reached: float
    n_ruin_events: int
    trades_between_ruins_avg: float | None
    avg_profit_per_win: float
    final_balance_unconstrained: float
    max_survivable_consecutive_losses: int
    final_balance_constrained: float
    total_deposited: float

    @property
    def net_result_including_deposits(self) -> float:
        """The number that actually answers 'did this grow the account': the ending
        balance minus every dollar it took to keep the account alive (the original
        stake plus one full starting_balance re-deposit per ruin event). A chart of
        the constrained balance alone can look like growth between ruin points while
        this number is deeply negative - each reset is a new deposit, not a recovery.
        """
        return self.final_balance_constrained - self.total_deposited


def max_survivable_losses(starting_balance: float, base_stake: float, multiplier: float = 2.0) -> int:
    """How many consecutive losses can this balance/stake combination absorb before
    it physically cannot place the next Martingale stake? Pure arithmetic on the
    stake sequence alone - doesn't depend on any outcome data, and is often the
    single most important number here.
    """
    balance = starting_balance
    stake = base_stake
    losses = 0
    while stake <= balance:
        balance -= stake
        losses += 1
        stake *= multiplier
    return losses


def simulate(
    outcomes: np.ndarray,
    *,
    payout_ratio: float,
    base_stake: float = 0.40,
    starting_balance: float = 10.0,
    multiplier: float = 2.0,
) -> MartingaleResult:
    """Runs the outcome sequence through a bounded ($starting_balance) account with
    classic Martingale staking (double after a loss, reset to base after a win).
    When the account can't afford the next required stake, that's a ruin event -
    the account resets to starting_balance so the simulation can keep measuring how
    often this happens across the whole sequence, not just report the first one.
    """
    balance = starting_balance
    stake = base_stake
    consecutive_losses = 0
    max_consecutive_losses = 0
    consecutive_wins = 0
    max_consecutive_wins = 0
    wins = 0
    trades_taken = 0
    ruin_events = 0
    trades_since_last_ruin = 0
    ruin_gaps: list[int] = []
    max_stake_reached = base_stake
    win_profits: list[float] = []

    # unconstrained leg: same win/loss sequence, infinite bankroll, no ruin resets -
    # shown ONLY to make explicit how much of any "profit" number depends on a
    # bankroll size this account does not actually have.
    unconstrained_balance = 0.0
    unconstrained_stake = base_stake

    for outcome in outcomes:
        # record the ATTEMPTED stake before any ruin reset - otherwise the stake that
        # actually triggered ruin gets silently overwritten by the reset base_stake
        # before it's ever recorded, hiding exactly the number that matters most here.
        max_stake_reached = max(max_stake_reached, stake)

        if stake > balance:
            ruin_events += 1
            ruin_gaps.append(trades_since_last_ruin)
            balance = starting_balance
            stake = base_stake
            consecutive_losses = 0
            trades_since_last_ruin = 0

        trades_taken += 1
        trades_since_last_ruin += 1

        if outcome == 1:
            profit = stake * (payout_ratio - 1)
            balance += profit
            win_profits.append(profit)
            wins += 1
            consecutive_wins += 1
            max_consecutive_wins = max(max_consecutive_wins, consecutive_wins)
            consecutive_losses = 0
            stake = base_stake
        else:
            balance -= stake
            consecutive_losses += 1
            max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)
            consecutive_wins = 0
            stake *= multiplier

        if outcome == 1:
            unconstrained_balance += unconstrained_stake * (payout_ratio - 1)
            unconstrained_stake = base_stake
        else:
            unconstrained_balance -= unconstrained_stake
            unconstrained_stake *= multiplier

    return MartingaleResult(
        n_trades=trades_taken,
        win_rate=wins / trades_taken if trades_taken else 0.0,
        max_consecutive_losses=max_consecutive_losses,
        max_consecutive_wins=max_consecutive_wins,
        max_stake_reached=max_stake_reached,
        n_ruin_events=ruin_events,
        trades_between_ruins_avg=float(np.mean(ruin_gaps)) if ruin_gaps else None,
        avg_profit_per_win=float(np.mean(win_profits)) if win_profits else 0.0,
        final_balance_unconstrained=unconstrained_balance,
        max_survivable_consecutive_losses=max_survivable_losses(starting_balance, base_stake, multiplier),
        final_balance_constrained=balance,
        total_deposited=starting_balance + ruin_events * starting_balance,
    )
