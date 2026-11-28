from deriv.precision import detect_decimals


def test_detects_three_decimals():
    prices = [4825.372, 4853.481, 4853.393, 100.0, 0.001]
    assert detect_decimals(prices) == 3


def test_detects_two_decimals():
    prices = [633.38, 633.49, 633.74, 100.0]
    assert detect_decimals(prices) == 2


def test_detects_zero_decimals_for_integers():
    prices = [100.0, 200.0, 300.0]
    assert detect_decimals(prices) == 0


def test_does_not_underdetect_when_higher_precision_is_present():
    # every value is a multiple of 0.01 except one that needs 0.001 - must return 3, not 2
    prices = [100.10, 100.20, 100.123]
    assert detect_decimals(prices) == 3


def test_tolerates_floating_point_representation_error():
    # 4825.372 * 1000 isn't exactly 4825372.0 in float64 - detection must still recognize
    # this as "3 decimals" via the tolerance, not spuriously require more precision
    assert detect_decimals([4825.372, 101.301]) == 3


def test_returns_none_for_empty_input():
    assert detect_decimals([]) is None


def test_returns_none_when_precision_exceeds_max_decimals():
    prices = [1.123456789]
    assert detect_decimals(prices, max_decimals=4) is None


def test_real_r75_sample_matches_research_findings_confirmed_precision():
    # RESEARCH_FINDINGS.md section 2: "pip_size confirmed live at 4 decimals" for R_75
    prices = [48232.8886, 48236.9939, 48254.3117]
    assert detect_decimals(prices) == 4
