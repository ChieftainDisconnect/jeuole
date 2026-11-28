import pytest

from research.stats.payout import breakeven_win_rate, edge, ev_per_stake


def test_breakeven_matches_prior_research_number():
    # RESEARCH_FINDINGS.md's background section cites a 54.1% breakeven line
    # for the original candlestick-pattern strategies - a payout of 1.85 per
    # 1 staked is the typical Deriv Rise/Fall payout that produces it.
    assert breakeven_win_rate(stake=1.0, payout=1.85) == pytest.approx(0.540540541, rel=1e-6)


def test_ev_zero_at_breakeven():
    stake, payout = 1.0, 1.85
    be = breakeven_win_rate(stake, payout)
    assert ev_per_stake(be, stake, payout) == pytest.approx(0.0, abs=1e-9)
    assert edge(be, stake, payout) == pytest.approx(0.0, abs=1e-9)


def test_ev_and_edge_hand_computed():
    # win_rate=0.6, stake=1, payout=1.85 -> ev = win_rate*payout/stake - 1 = 0.6*1.85 - 1 = 0.11
    assert ev_per_stake(0.6, stake=1.0, payout=1.85) == pytest.approx(0.11, rel=1e-9)
    # edge = win_rate - breakeven = 0.6 - (1/1.85)
    assert edge(0.6, stake=1.0, payout=1.85) == pytest.approx(0.6 - 1 / 1.85, rel=1e-9)


def test_negative_ev_below_breakeven():
    assert ev_per_stake(0.5, stake=1.0, payout=1.85) < 0
    assert edge(0.5, stake=1.0, payout=1.85) < 0


@pytest.mark.parametrize("stake,payout", [(0, 1.85), (-1, 1.85), (1, 0), (1, -1.85)])
def test_invalid_stake_or_payout_raises(stake, payout):
    with pytest.raises(ValueError):
        breakeven_win_rate(stake, payout)


def test_win_rate_out_of_range_raises():
    with pytest.raises(ValueError):
        ev_per_stake(1.5, stake=1.0, payout=1.85)
