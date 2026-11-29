"""Minimal client for a local llama.cpp server (OpenAI-compatible API).

Start the server separately, for example:

    llama-server -m Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf --alias local -c 8192 -ngl 999 --jinja --reasoning-budget 0 --port 8080

Only the standard library is used. Every call asks for JSON that matches a
schema; llama-server turns the schema into a grammar, so the model cannot emit
values outside the allowed enums.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

DEFAULT_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "local")


class LLM(Protocol):
    def json(self, system: str, user: str, schema: dict, max_tokens: int = 512) -> dict: ...


class LocalLLM:
    def __init__(self, base_url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.calls = 0
        self.seconds = 0.0
        self.last_logprobs: list[dict] = []  # per-token logprobs of the last reply (when requested)

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 512, logprobs: bool = False) -> dict:
        content = self._complete(system, user, schema, max_tokens, logprobs)
        if not content.strip():
            # Some chat templates still emit hidden reasoning that exhausts the
            # token budget before any JSON appears; retry once with more room.
            content = self._complete(system, user, schema, max_tokens * 4, logprobs)
        try:
            return json.loads(content)
        except json.JSONDecodeError as error:
            raise ValueError(f"The model returned invalid JSON: {content[:200]!r}") from error

    def _complete(self, system: str, user: str, schema: dict, max_tokens: int, logprobs: bool = False) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema}},
            # Thinking tokens are not needed for these short, constrained tasks.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if logprobs:
            body.update({"logprobs": True, "top_logprobs": 10})
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:  # the server answered, but refused the request
            detail = error.read().decode("utf-8", "replace")[:300]
            raise ValueError(f"LLM server rejected the request ({error.code}): {detail}") from error
        except urllib.error.URLError as error:
            raise ConnectionError(
                f"No LLM server at {self.base_url} ({error}). Start llama-server first; see README."
            ) from error
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - started
        choice = payload["choices"][0]
        self.last_logprobs = (choice.get("logprobs") or {}).get("content") or []
        return choice["message"].get("content") or ""
