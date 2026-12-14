"""Build clean/defect counterfactual pairs from scenario templates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from tr_callqa.data.scenarios import DEFECTS, SCENARIOS, generate_dialogue
from tr_callqa.data.schema import Turn


@dataclass(frozen=True)
class SyntheticPair:
    pair_id: str
    scenario: str
    domain: str
    defect: str
    seed: int
    clean_turns: tuple[Turn, ...]
    defect_turns: tuple[Turn, ...]


def build_pairs(
    n_pairs: int,
    seed: int = 14,
    defects: tuple[str, ...] = DEFECTS,
) -> list[SyntheticPair]:
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1")
    if not defects:
        raise ValueError("at least one defect is required")

    scenarios = list(SCENARIOS)
    pairs = []
    for index in range(n_pairs):
        key = scenarios[index % len(scenarios)]
        defect = defects[index % len(defects)]
        pair_seed = seed + index
        scenario, clean_turns, _ = generate_dialogue(key, seed=pair_seed, defects=[])
        _, defect_turns, _ = generate_dialogue(key, seed=pair_seed, defects=[defect])
        pairs.append(
            SyntheticPair(
                pair_id=f"pair_{index:04d}",
                scenario=scenario.key,
                domain=scenario.domain,
                defect=defect,
                seed=pair_seed,
                clean_turns=tuple(clean_turns),
                defect_turns=tuple(defect_turns),
            )
        )
    return pairs


def write_pairs_jsonl(pairs: list[SyntheticPair], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            for condition, turns in (
                ("clean", pair.clean_turns),
                ("defect", pair.defect_turns),
            ):
                handle.write(
                    json.dumps(
                        {
                            "pair_id": pair.pair_id,
                            "scenario": pair.scenario,
                            "domain": pair.domain,
                            "defect": pair.defect,
                            "condition": condition,
                            "seed": pair.seed,
                            "turns": [asdict(turn) for turn in turns],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    return out
