"""OpenCode `generate/decisions` judge adapter.

The adapter is deliberately thin: OpenCode returns probability-weighted scores
and confidence, which we map onto the empathy rubric.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request

from tr_callqa.empathy.rubric import EmpathyRubric
from tr_callqa.judge.base import JudgeResult, JudgeScore
from tr_callqa.judge.prompt import build_decision_payload


class OpenCodeDecisionsJudge:
    def __init__(
        self,
        provider_id: str,
        model_id: str,
        command: str = "opencode",
        api_base: str | None = None,
        timeout: int = 180,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self.command = command
        self.api_base = api_base
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"opencode:{self.provider_id}/{self.model_id}"

    def _call(self, payload: dict) -> dict:
        if self.api_base:
            url = self.api_base.rstrip("/") + "/api/experimental/generate/decisions"
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))

        command = [
            self.command,
            "api",
            "post",
            "/api/experimental/generate/decisions",
            "--data",
            json.dumps(payload, ensure_ascii=False),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "`opencode` CLI not found. Run this from an environment where the "
                "OpenCode CLI is on PATH, or pass --api-base."
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"opencode decisions failed ({result.returncode}): {result.stderr.strip()}"
            )
        return json.loads(result.stdout)

    def score(self, task: dict, rubric: EmpathyRubric) -> JudgeResult:
        payload = build_decision_payload(
            task,
            rubric,
            provider_id=self.provider_id,
            model_id=self.model_id,
        )
        raw = self._call(payload)
        data = raw.get("data", raw)
        answers = data.get("answers", [])
        scores: dict[str, JudgeScore] = {}

        for answer in answers:
            if answer.get("type") != "score":
                continue
            name = answer.get("name", "")
            if name not in rubric.dimension_ids:
                continue
            probabilities = {
                int(item["value"]): float(item["probability"])
                for item in answer.get("probabilities", [])
                if "value" in item and "probability" in item
            }
            scores[name] = JudgeScore(
                dimension=name,
                score=float(answer["score"]),
                confidence=float(answer.get("confidence", 0.0)),
                probabilities=probabilities,
            )

        missing = set(rubric.dimension_ids) - set(scores)
        if missing:
            raise ValueError(f"judge did not return dimensions: {sorted(missing)}")

        overall = rubric.weighted_score({name: score.score for name, score in scores.items()})
        return JudgeResult(
            task_id=task["task_id"],
            judge=self.name,
            scores=scores,
            overall=overall,
            raw=raw,
        )
