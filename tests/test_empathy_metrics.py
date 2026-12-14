import pytest

from tr_callqa.empathy.metrics import (
    cohen_kappa,
    concordance_correlation_coefficient,
    group_by_task,
    icc_2_1,
    icc_2_k,
    pairwise_qwk,
    quadratic_weighted_kappa,
)


def test_qwk_perfect_agreement() -> None:
    assert quadratic_weighted_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == 1.0


def test_qwk_complete_disagreement() -> None:
    assert quadratic_weighted_kappa([0, 0, 0, 0], [4, 4, 4, 4]) == 0.0


def test_qwk_is_symmetric() -> None:
    left = [0, 1, 2, 3, 4]
    right = [0, 1, 2, 4, 4]
    assert quadratic_weighted_kappa(left, right) == pytest.approx(
        quadratic_weighted_kappa(right, left)
    )


def test_cohen_kappa_perfect() -> None:
    assert cohen_kappa([0, 1, 2], [0, 1, 2]) == 1.0


def test_icc_perfect() -> None:
    matrix = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    assert icc_2_1(matrix) == pytest.approx(1.0)


def test_icc_disagreement_below_one() -> None:
    matrix = [[0.0, 4.0], [1.0, 3.0], [2.0, 2.0], [3.0, 1.0]]
    assert icc_2_1(matrix) < 1.0


def test_icc_drops_incomplete_rows() -> None:
    matrix = [[0.0, 0.0], [1.0, float("nan")], [2.0, 2.0]]
    assert icc_2_1(matrix) == pytest.approx(1.0)


def test_pairwise_qwk_and_grouping() -> None:
    annotations = [
        {"task_id": "t1", "rater_id": "a", "overall": 3.0},
        {"task_id": "t1", "rater_id": "b", "overall": 3.0},
        {"task_id": "t2", "rater_id": "a", "overall": 2.0},
        {"task_id": "t2", "rater_id": "b", "overall": 1.0},
    ]
    grouped = group_by_task(annotations)
    pairs = pairwise_qwk(grouped)
    assert len(pairs) == 1
    assert pairs[0]["n"] == 2
    assert pairs[0]["qwk"] is not None
    assert 0.0 <= float(pairs[0]["qwk"]) <= 1.0


def test_constant_agreement_is_undefined_not_perfect() -> None:
    assert quadratic_weighted_kappa([4, 4, 4], [4, 4, 4]) is None
    assert cohen_kappa([4, 4, 4], [4, 4, 4]) is None
    assert icc_2_1([[2, 2], [2, 2], [2, 2]]) is None


def test_icc_2_k_is_defined() -> None:
    value = icc_2_k([[0, 0], [1, 1], [2, 2], [3, 3]])
    assert value == pytest.approx(1.0)


def test_ccc_perfect_and_undefined() -> None:
    assert concordance_correlation_coefficient([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert concordance_correlation_coefficient([2, 2, 2], [2, 2, 2]) is None


def test_out_of_range_rating_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        quadratic_weighted_kappa([0, 5], [0, 4])
