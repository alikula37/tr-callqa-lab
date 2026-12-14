"""MCP server exposing the lab to OpenCode.

Run with:
    uv run python -m tr_callqa.mcp_server

FastMCP is optional; the plain functions below are importable and testable
without it.
"""

from __future__ import annotations

from pathlib import Path

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.mock import MockJudge
from tr_callqa.qa.scorecard import load_qa_rubric
from tr_callqa.rag.compliance import check_compliance as _check_compliance
from tr_callqa.rag.compliance import default_retriever

ROOT = Path(__file__).resolve().parents[2]
EMPATHY_RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
QA_RUBRIC = ROOT / "rubrics" / "qa_v1.json"

_empathy = load_rubric(EMPATHY_RUBRIC)
_qa = load_qa_rubric(QA_RUBRIC)
_retriever = default_retriever()


def get_rubric(kind: str = "empathy") -> dict:
    """Return the empathy or QA rubric as JSON-serializable data."""
    if kind == "qa":
        return {
            "version": _qa.version,
            "criteria": [
                {
                    "id": criterion.id,
                    "name_tr": criterion.name_tr,
                    "weight": criterion.weight,
                    "critical": criterion.critical,
                    "gate_min": criterion.gate_min,
                }
                for criterion in _qa.criteria
            ],
        }
    if kind == "empathy":
        return {
            "version": _empathy.version,
            "dimensions": [
                {
                    "id": dimension.id,
                    "name_tr": dimension.name_tr,
                    "weight": dimension.weight,
                }
                for dimension in _empathy.dimensions
            ],
        }
    raise ValueError("kind must be 'empathy' or 'qa'")


def aggregate_empathy(scores: dict, missing: dict | None = None) -> dict:
    """Compute the weighted empathy score from dimension scores."""
    overall = _empathy.weighted_score(scores, missing or {})
    return {"overall": overall, "label": _empathy.score_label(overall)}


def score_empathy(task: dict) -> dict:
    """Score one task with the deterministic mock judge (plumbing/demo)."""
    result = MockJudge().score(task, _empathy)
    return {
        "task_id": result.task_id,
        "overall": result.overall,
        "scores": {
            name: {"score": score.score, "confidence": score.confidence}
            for name, score in result.scores.items()
        },
        "judge": result.judge,
    }


def evaluate_qa(
    scores: dict,
    missing: dict | None = None,
    not_applicable: dict | None = None,
) -> dict:
    """Evaluate the QA scorecard and critical gate."""
    return _qa.evaluate(scores, missing=missing or {}, not_applicable=not_applicable or {})


def check_compliance(text: str, context: str = "") -> dict:
    """Run the rule-based compliance baseline."""
    return _check_compliance(text, _retriever, context=context).to_dict()


def create_mcp_server():
    """Create the FastMCP server. Imported lazily so tests need no MCP dependency."""
    from fastmcp import FastMCP

    mcp = FastMCP("callqa")
    for function in (
        get_rubric,
        aggregate_empathy,
        score_empathy,
        evaluate_qa,
        check_compliance,
    ):
        mcp.tool()(function)
    return mcp


def main() -> None:
    create_mcp_server().run()


if __name__ == "__main__":
    main()
