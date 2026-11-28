# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import pandas as pd
import pytest

from research.stats.validation import meets_min_sample, three_way_split


def _df(n):
    return pd.DataFrame({"value": range(n)})


def test_three_way_split_sizes_hand_computed():
    # n=100, in_sample_frac=0.5 -> 50, out_of_sample_frac=0.3 -> 30, remainder -> holdout=20
    split = three_way_split(_df(100), in_sample_frac=0.5, out_of_sample_frac=0.3)
    assert len(split.in_sample) == 50
    assert len(split.out_of_sample) == 30
    assert len(split.holdout) == 20


def test_three_way_split_is_chronological_and_non_overlapping():
    split = three_way_split(_df(100), in_sample_frac=0.5, out_of_sample_frac=0.3)
    assert split.in_sample["value"].max() == 49
    assert split.out_of_sample["value"].min() == 50
    assert split.out_of_sample["value"].max() == 79
    assert split.holdout["value"].min() == 80
    assert split.holdout["value"].max() == 99


def test_three_way_split_default_fractions_leave_a_holdout():
    split = three_way_split(_df(1000))
    assert len(split.holdout) > 0
    assert len(split.in_sample) + len(split.out_of_sample) + len(split.holdout) == 1000


@pytest.mark.parametrize("in_sample_frac,oos_frac", [(0.7, 0.3), (0.5, 0.6), (1.0, 0.0), (0.0, 0.5)])
def test_three_way_split_rejects_fractions_leaving_no_holdout(in_sample_frac, oos_frac):
    with pytest.raises(ValueError):
        three_way_split(_df(100), in_sample_frac=in_sample_frac, out_of_sample_frac=oos_frac)


def test_meets_min_sample_hand_computed():
    assert meets_min_sample(500) is True
    assert meets_min_sample(499) is False
    assert meets_min_sample(499, minimum=100) is True
