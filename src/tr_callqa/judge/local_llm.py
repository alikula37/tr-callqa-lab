"""OpenAI-compatible local LLM judge (Ollama, llama.cpp server)."""

from __future__ import annotations

import json
import urllib.request

from tr_callqa.empathy.rubric import EmpathyRubric
from tr_callqa.judge.base import JudgeResult, JudgeScore
from tr_callqa.judge.prompt import SYSTEM_PROMPT, build_judge_prompt


def parse_json_content(text: str) -> dict:
    """Parse JSON from a model response, tolerating markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


class LocalLLMJudge:
    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434/v1/chat/completions",
        model: str = "qwen2.5:3b-instruct",
        temperature: float = 0.0,
        timeout: int = 180,
        api_key: str | None = None,
        max_tokens: int = 640,
        prompt_variant: str = "default",
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.prompt_variant = prompt_variant

    @property
    def name(self) -> str:
        return f"local:{self.model}"

    def _request(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    def score(self, task: dict, rubric: EmpathyRubric) -> JudgeResult:
        content = self._request(build_judge_prompt(task, rubric, variant=self.prompt_variant))
        raw = parse_json_content(content)
        scores: dict[str, JudgeScore] = {}
        for dimension in rubric.dimensions:
            item = raw.get("scores", {}).get(dimension.id, {})
            if not item:
                raise ValueError(f"judge did not return dimension {dimension.id}")
            scores[dimension.id] = JudgeScore(
                dimension=dimension.id,
                score=float(item["score"]),
                confidence=float(item.get("confidence", 0.0)),
                evidence=str(item.get("evidence", "")),
            )

        overall = rubric.weighted_score({name: score.score for name, score in scores.items()})
        return JudgeResult(
            task_id=task["task_id"],
            judge=self.name,
            scores=scores,
            overall=overall,
            raw=raw,
        )
