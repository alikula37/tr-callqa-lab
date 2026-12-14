import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "evaluate_hybrid_judges",
        ROOT / "scripts" / "evaluate_hybrid_judges.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_evaluate_scores_counts_direction() -> None:
    module = _load_module()
    scores = {
        "pair_0001": {"clean": 3.0, "defect": 2.0},
        "pair_0002": {"clean": 2.0, "defect": 2.5},
    }
    meta = {
        "pair_0001": {"defect": "missing_empathy"},
        "pair_0002": {"defect": "wrong_policy"},
    }
    result = module.evaluate_scores(scores, meta)
    assert result["detected"] == 1
    assert result["missed_pairs"] == ["pair_0002"]


def test_union_with_compliance_closes_judge_miss() -> None:
    module = _load_module()
    result = {"n_pairs": 2, "missed_pairs": ["pair_0001"]}
    signals = {
        "pair_0000": {"signal": True, "clean_flagged": False},
        "pair_0001": {"signal": True, "clean_flagged": False},
    }
    union = module.union_with_compliance(result, signals)
    assert union["detected"] == 2
    assert union["missed_pairs"] == []
    assert union["clean_flagged"] == 0
