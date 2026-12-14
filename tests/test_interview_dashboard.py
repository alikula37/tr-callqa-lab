import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_interview_dashboard",
        ROOT / "scripts" / "build_interview_dashboard.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dashboard_data_covers_all_pairs_and_models() -> None:
    data = _load_builder().build_data()
    assert data["meta"]["pairs"] == 40
    assert data["meta"]["calls"] == 80
    assert len(data["models"]) == 3
    assert len(data["pairs"]) == 40
    assert data["overlap"]["pairs_with_no_model_correct"] == 0
    for pair in data["pairs"]:
        assert set(pair["models"]) == {"local", "gemini", "jev"}
        assert pair["defect"] in data["defects"]
        assert pair["scenario"] in data["scenarios"]
