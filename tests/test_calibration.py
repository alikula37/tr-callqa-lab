import pytest

from tr_callqa.eval.calibration import (
    IsotonicCalibrator,
    brier_score,
    calibration_slope_intercept,
    expected_calibration_error,
    reliability_curve,
    risk_coverage_curve,
)


def test_ece_perfect_is_zero() -> None:
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0


def test_ece_confident_and_wrong_is_one() -> None:
    assert expected_calibration_error([1, 1], [0.0, 0.0]) == 1.0


def test_reliability_curve_counts() -> None:
    rows = reliability_curve([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], n_bins=2)
    assert sum(row["count"] for row in rows) == 4


def test_brier_score() -> None:
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0
    assert brier_score([0, 1], [1.0, 0.0]) == 1.0


def test_risk_coverage_curve() -> None:
    rows = risk_coverage_curve([0.9, 0.8, 0.1], [1, 0, 0])
    assert abs(rows[0]["coverage"] - 1 / 3) < 1e-3
    assert rows[0]["risk"] == 0.0
    assert rows[1]["risk"] == 0.5


def test_isotonic_is_monotone() -> None:
    calibrator = IsotonicCalibrator().fit([0, 0, 1, 1], [0.0, 0.2, 0.8, 1.0])
    predictions = calibrator.predict([0.0, 0.1, 0.5, 0.9, 1.0])
    assert predictions == sorted(predictions)
    assert all(0.0 <= value <= 1.0 for value in predictions)


def test_isotonic_learns_separation() -> None:
    calibrator = IsotonicCalibrator().fit([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    low = calibrator.predict([0.15])[0]
    high = calibrator.predict([0.85])[0]
    assert low < high


def test_isotonic_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        IsotonicCalibrator().predict([0.5])


def test_empty_calibration_is_undefined() -> None:
    assert expected_calibration_error([], []) is None
    assert brier_score([], []) is None


def test_invalid_probability_is_rejected() -> None:
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        expected_calibration_error([1], [1.7])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        brier_score([1], [1.7])


def test_calibration_slope_intercept() -> None:
    assert calibration_slope_intercept([0, 1, 2], [0, 1, 2]) == (1.0, 0.0)
    assert calibration_slope_intercept([2, 2, 2], [0, 1, 2]) is None
