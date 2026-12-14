from tr_callqa.eval.synthetic import pairwise_detection, summarize_synthetic

ROWS = [
    {"pair_id": "p1", "condition": "clean", "model": "a", "overall": 3.0},
    {"pair_id": "p1", "condition": "defect", "model": "a", "overall": 1.5},
    {"pair_id": "p1", "condition": "clean", "model": "b", "overall": 2.8},
    {"pair_id": "p1", "condition": "defect", "model": "b", "overall": 1.7},
    {"pair_id": "p2", "condition": "clean", "model": "a", "overall": 2.0},
    {"pair_id": "p2", "condition": "defect", "model": "a", "overall": 2.2},
]


def test_pairwise_detection() -> None:
    detections = pairwise_detection(ROWS)
    assert len(detections) == 3
    assert sum(item["correct"] for item in detections) == 2


def test_summarize_synthetic() -> None:
    summary = summarize_synthetic(ROWS)
    assert summary["n_pairs"] == 2
    assert summary["n_models"] == 2
    assert summary["detection_rate"] == round(2 / 3, 4)
    assert summary["by_model_delta"]["a"]["mean_delta"] == 0.65
    assert summary["model_disagreement"]["max_abs_difference"] == 0.2
