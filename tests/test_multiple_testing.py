from research.stats.multiple_testing import benjamini_hochberg, bonferroni_alpha


def test_bonferroni_alpha_hand_computed():
    assert bonferroni_alpha(100, 0.05) == 0.0005
    assert bonferroni_alpha(1, 0.05) == 0.05


def test_bonferroni_scales_down_as_tests_grow():
    assert bonferroni_alpha(500, 0.05) < bonferroni_alpha(50, 0.05)


def test_benjamini_hochberg_classic_example():
    # textbook example: 4 of 5 p-values survive BH at fdr=0.05
    # thresholds = (k/5)*0.05 = [0.01, 0.02, 0.03, 0.04, 0.05]
    # ranked p  =                [0.01, 0.02, 0.03, 0.04, 0.20]
    # -> first four pass (0.20 > 0.05 fails)
    p_values = [0.01, 0.02, 0.03, 0.04, 0.20]
    result = benjamini_hochberg(p_values, fdr=0.05)
    assert result == [True, True, True, True, False]


def test_benjamini_hochberg_single_test_boundary():
    assert benjamini_hochberg([0.05], fdr=0.05) == [True]
    assert benjamini_hochberg([0.06], fdr=0.05) == [False]


def test_benjamini_hochberg_nothing_passes():
    result = benjamini_hochberg([0.5, 0.6, 0.7], fdr=0.05)
    assert result == [False, False, False]


def test_benjamini_hochberg_everything_passes():
    result = benjamini_hochberg([0.001, 0.002, 0.003], fdr=0.05)
    assert result == [True, True, True]


def test_benjamini_hochberg_empty_input():
    assert benjamini_hochberg([], fdr=0.05) == []


def test_benjamini_hochberg_order_independent_of_input_order():
    # same set of p-values, different input order -> same per-index verdicts
    p_values = [0.20, 0.01, 0.04, 0.03, 0.02]
    result = benjamini_hochberg(p_values, fdr=0.05)
    # index 0 (p=0.20) is the only failure, matching the classic-example set
    assert result == [False, True, True, True, True]
