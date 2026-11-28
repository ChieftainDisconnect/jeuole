"""Hand-traced tests for the Martingale simulator - every number below is
computed by hand in the accompanying comments before being asserted, not
derived from the implementation itself.
"""

import numpy as np
import pytest

from research.engine.martingale import max_survivable_losses, simulate


def test_max_survivable_losses_hand_traced():
    # balance=10.00, stake sequence 0.40, 0.80, 1.60, 3.20, 6.40, ...
    # after loss 1: balance 9.60, next stake 0.80 (affordable)
    # after loss 2: balance 8.80, next stake 1.60 (affordable)
    # after loss 3: balance 7.20, next stake 3.20 (affordable)
    # after loss 4: balance 4.00, next stake 6.40 -> NOT affordable (6.40 > 4.00)
    # -> survives exactly 4 consecutive losses
    assert max_survivable_losses(10.0, 0.40, 2.0) == 4


def test_max_survivable_losses_scales_with_balance():
    assert max_survivable_losses(100.0, 0.40, 2.0) > max_survivable_losses(10.0, 0.40, 2.0)


def test_simulate_hand_traced_five_losses_then_a_win_triggers_one_ruin():
    # outcomes: loss,loss,loss,loss,loss,win - with balance=10, base=0.40, the 5th
    # consecutive loss requires stake=6.40 but only 4.00 remains (see test above) ->
    # ruin on the 5th trade, account resets to 10.00, stake resets to 0.40, and that
    # reset loss (the same outcome, now at base stake) plus the following win are the
    # last two trades of the 6-trade sequence.
    outcomes = np.array([0, 0, 0, 0, 0, 1], dtype=float)
    result = simulate(outcomes, payout_ratio=1.92, base_stake=0.40, starting_balance=10.0, multiplier=2.0)

    assert result.n_trades == 6
    assert result.n_ruin_events == 1
    assert result.trades_between_ruins_avg == pytest.approx(4.0)
    assert result.max_consecutive_losses == 4  # capped by the ruin reset, never reaches 5
    assert result.max_consecutive_wins == 1
    assert result.max_stake_reached == pytest.approx(6.40)
    assert result.win_rate == pytest.approx(1 / 6)
    # win after reset: stake=0.80 (one loss at base since the reset), profit = 0.80*(1.92-1) = 0.736
    assert result.avg_profit_per_win == pytest.approx(0.736)
    assert result.max_survivable_consecutive_losses == 4
    # after the ruin reset (deposit #2 of $10) - loss at base (9.60) then win of 0.736 -> 10.336
    assert result.final_balance_constrained == pytest.approx(10.336)
    # 1 ruin event -> total put in = starting 10.00 + 1 re-deposit of 10.00 = 20.00
    assert result.total_deposited == pytest.approx(20.0)
    assert result.net_result_including_deposits == pytest.approx(10.336 - 20.0)


def test_simulate_unconstrained_leg_hand_traced_underrecovery_below_2x_payout():
    # with an infinite bankroll (no ruin resets), the same 5 losses then a win:
    # -0.40 -0.80 -1.60 -3.20 -6.40 = -12.40 cumulative, then win at stake 12.80:
    # profit = 12.80 * (1.92-1) = 12.80*0.92 = 11.776 -> final = -12.40 + 11.776 = -0.624
    # NOT a full recovery - classic doubling assumes an exactly-2.0 payout (fair coin);
    # a real ~1.92 payout means even "letting it ride" underrecovers after a loss streak.
    outcomes = np.array([0, 0, 0, 0, 0, 1], dtype=float)
    result = simulate(outcomes, payout_ratio=1.92, base_stake=0.40, starting_balance=10.0, multiplier=2.0)
    assert result.final_balance_unconstrained == pytest.approx(-0.624, abs=1e-9)


def test_simulate_all_wins_no_ruin_and_win_rate_one():
    outcomes = np.array([1, 1, 1, 1, 1], dtype=float)
    result = simulate(outcomes, payout_ratio=1.92, base_stake=0.40, starting_balance=10.0, multiplier=2.0)
    assert result.n_ruin_events == 0
    assert result.win_rate == pytest.approx(1.0)
    assert result.max_consecutive_wins == 5
    assert result.max_consecutive_losses == 0
    # every win is at base stake (reset after each win) -> profit = 0.40*0.92 = 0.368 each
    assert result.avg_profit_per_win == pytest.approx(0.40 * 0.92)


def test_simulate_empty_outcomes_returns_zeroed_result():
    result = simulate(np.array([], dtype=float), payout_ratio=1.92, base_stake=0.40, starting_balance=10.0)
    assert result.n_trades == 0
    assert result.win_rate == 0.0
    assert result.n_ruin_events == 0
