"""FastAPI app for local demos and the MCP/agent layer."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.mock import MockJudge
from tr_callqa.qa.scorecard import load_qa_rubric
from tr_callqa.rag.compliance import check_compliance, default_retriever

ROOT = Path(__file__).resolve().parents[3]
EMPATHY_RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
QA_RUBRIC = ROOT / "rubrics" / "qa_v1.json"


class ComplianceRequest(BaseModel):
    text: str
    context: str = ""


class QAEvaluateRequest(BaseModel):
    scores: dict[str, float]
    missing: dict[str, str] = Field(default_factory=dict)
    not_applicable: dict[str, str] = Field(default_factory=dict)


class EmpathyScoresRequest(BaseModel):
    scores: dict[str, float]
    missing: dict[str, str] = Field(default_factory=dict)


class EmpathyTaskRequest(BaseModel):
    task: dict


def create_app() -> FastAPI:
    app = FastAPI(title="tr-callqa-lab", version="0.1.4")
    empathy_rubric = load_rubric(EMPATHY_RUBRIC)
    qa_rubric = load_qa_rubric(QA_RUBRIC)
    retriever = default_retriever()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/rubrics/empathy")
    def empathy_rubric_endpoint() -> dict:
        return {
            "version": empathy_rubric.version,
            "language": empathy_rubric.language,
            "dimensions": [
                {
                    "id": dimension.id,
                    "name_tr": dimension.name_tr,
                    "weight": dimension.weight,
                    "anchors": dimension.anchors,
                }
                for dimension in empathy_rubric.dimensions
            ],
        }

    @app.get("/rubrics/qa")
    def qa_rubric_endpoint() -> dict:
        return {
            "version": qa_rubric.version,
            "language": qa_rubric.language,
            "criteria": [
                {
                    "id": criterion.id,
                    "name_tr": criterion.name_tr,
                    "weight": criterion.weight,
                    "critical": criterion.critical,
                    "gate_min": criterion.gate_min,
                    "anchors": criterion.anchors,
                }
                for criterion in qa_rubric.criteria
            ],
        }

    @app.post("/empathy/aggregate")
    def empathy_aggregate(request: EmpathyScoresRequest) -> dict:
        return {
            "overall": empathy_rubric.weighted_score(request.scores, request.missing),
            "label": empathy_rubric.score_label(
                empathy_rubric.weighted_score(request.scores, request.missing)
            ),
        }

    @app.post("/empathy/score")
    def empathy_score(request: EmpathyTaskRequest) -> dict:
        result = MockJudge().score(request.task, empathy_rubric)
        return {
            "task_id": result.task_id,
            "overall": result.overall,
            "scores": {
                name: {"score": score.score, "confidence": score.confidence}
                for name, score in result.scores.items()
            },
            "judge": result.judge,
        }

    @app.post("/qa/evaluate")
    def qa_evaluate(request: QAEvaluateRequest) -> dict:
        return qa_rubric.evaluate(
            request.scores,
            missing=request.missing,
            not_applicable=request.not_applicable,
        )

    @app.post("/compliance/check")
    def compliance_check(request: ComplianceRequest) -> dict:
        return check_compliance(request.text, retriever, context=request.context).to_dict()

    return app


app = create_app()
