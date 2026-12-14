import numpy as np
import pytest

from tr_callqa.steering.activation import (
    apply_steering,
    contrastive_direction,
    cosine_similarity,
    dose_response,
)


def test_contrastive_direction_is_normalized() -> None:
    positive = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    negative = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    direction = contrastive_direction(positive, negative)
    assert direction.shape == (2,)
    assert float(np.linalg.norm(direction)) == pytest.approx(1.0)
    assert direction.tolist() == pytest.approx([1.0, 0.0])


def test_apply_steering_and_dose_response() -> None:
    hidden = np.zeros((1, 3), dtype=np.float32)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    steered = apply_steering(hidden, direction, 0.5)
    assert steered.tolist()[0] == pytest.approx([0.5, 0.0, 0.0])
    doses = dose_response(hidden, direction, alphas=(0.0, 0.5, 1.0))
    assert set(doses) == {0.0, 0.5, 1.0}


def test_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        apply_steering(np.zeros((1, 2)), np.zeros(3), 0.5)


def test_cosine_similarity() -> None:
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0
