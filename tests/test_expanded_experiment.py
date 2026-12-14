import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "evaluate_expanded_experiment",
        ROOT / "scripts" / "evaluate_expanded_experiment.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_wilson_interval_is_bounded() -> None:
    module = _load_module()
    low, high = module.wilson(115, 120)
    assert 0.0 <= low < 0.9583 < high <= 1.0
    assert module.wilson(0, 0) == (0.0, 0.0)


def test_union_closes_missed_pairs() -> None:
    module = _load_module()
    result = {"n_pairs": 3, "missed_pairs": ["pair_0002"]}
    signals = {
        "pair_0000": {"signal": True, "clean_flagged": False},
        "pair_0001": {"signal": False, "clean_flagged": False},
        "pair_0002": {"signal": True, "clean_flagged": False},
    }
    union = module.union(result, signals)
    assert union["detected"] == 3
    assert union["missed_pairs"] == []
    assert union["clean_flagged"] == 0
