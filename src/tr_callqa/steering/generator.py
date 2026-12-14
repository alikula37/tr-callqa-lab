"""Response generators for steering experiments."""

from __future__ import annotations

import json
import subprocess
import urllib.request

from tr_callqa.judge.prompt import SYSTEM_PROMPT


class MockGenerator:
    """Deterministic generator for harness tests, not a model result."""

    def __init__(self, model: str = "mock-generator") -> None:
        self.model = model

    @property
    def name(self) -> str:
        return self.model

    def generate(self, task: dict, system_prompt: str, exemplars=None) -> str:
        empathetic = any(
            marker in system_prompt.lower() for marker in ("empati", "duygu", "kabul et")
        )
        if empathetic:
            return (
                "Sizi anlıyorum, bu durum gerçekten can sıkıcı. "
                "Hemen kontrol edip somut bir sonraki adımı paylaşacağım."
            )
        return "Talebinizi aldım, kontrol ediyorum."


class LocalChatGenerator:
    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434/v1/chat/completions",
        model: str = "qwen2.5:3b-instruct",
        temperature: float = 0.0,
        timeout: int = 180,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"local:{self.model}"

    def generate(self, task: dict, system_prompt: str, exemplars=None) -> str:
        from tr_callqa.steering.prompts import build_response_prompt

        prompt = build_response_prompt(task, system_prompt, exemplars)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "stream": False,
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()


class OpenCodeTextGenerator:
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

    def generate(self, task: dict, system_prompt: str, exemplars=None) -> str:
        from tr_callqa.steering.prompts import build_response_prompt

        prompt = build_response_prompt(task, system_prompt, exemplars)
        payload = {
            "prompt": prompt,
            "model": {"providerID": self.provider_id, "id": self.model_id},
        }
        if self.api_base:
            url = self.api_base.rstrip("/") + "/api/experimental/generate/text"
            request = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            return body["data"]["text"].strip()

        command = [
            self.command,
            "api",
            "post",
            "/api/experimental/generate/text",
            "--data",
            json.dumps(payload, ensure_ascii=False),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())
        body = json.loads(result.stdout)
        return body["data"]["text"].strip()
