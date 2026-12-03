"""Minimal client for any OpenAI-compatible chat-completions endpoint.

One code path covers every backend we use:
  - Ollama on the GPU VM (compose):  LLM_BASE_URL=http://ollama:11434/v1
  - Ollama on a laptop:              LLM_BASE_URL=http://localhost:11434/v1
  - a hosted API with an OpenAI-compatible endpoint (OpenAI, Gemini, vLLM, ...)

Environment:
  LLM_BASE_URL   default http://localhost:11434/v1 (Ollama)
  LLM_MODEL      default: first model the server lists (fine when the server has one model)
  LLM_API_KEY    sent as a Bearer token if set
  LLM_TIMEOUT    seconds to wait for the first token (default 300; CPU-only Ollama is slow)
"""

from __future__ import annotations

import json
import os
from typing import Iterator

import requests

DEFAULT_BASE_URL = "http://localhost:11434/v1"   # Ollama


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float | None = None):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._model = model or os.environ.get("LLM_MODEL") or None
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.timeout = timeout or float(os.environ.get("LLM_TIMEOUT", "300"))

    # ------------------------------------------------------------ helpers
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def list_models(self) -> list[str]:
        r = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=10)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    @property
    def model(self) -> str:
        if not self._model:
            try:
                models = self.list_models()
            except requests.RequestException as e:
                raise LLMError(f"LLM server at {self.base_url} is not reachable: {e}") from e
            if not models:
                raise LLMError(f"LLM server at {self.base_url} lists no models; set LLM_MODEL")
            self._model = models[0]
        return self._model

    def ready(self) -> bool:
        try:
            return bool(self.model)
        except LLMError:
            return False

    # ------------------------------------------------------------ chat
    def _payload(self, messages: list[dict], stream: bool, temperature: float, max_tokens: int) -> dict:
        return {"model": self.model, "messages": messages, "stream": stream,
                "temperature": temperature, "max_tokens": max_tokens}

    def chat(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 1024) -> str:
        try:
            r = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), timeout=self.timeout,
                              json=self._payload(messages, False, temperature, max_tokens))
        except requests.RequestException as e:
            raise LLMError(f"LLM request failed: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"LLM returned HTTP {r.status_code}: {r.text[:500]}")
        return r.json()["choices"][0]["message"]["content"] or ""

    def stream(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 1024) -> Iterator[str]:
        """Yield text deltas as they arrive (server-sent events)."""
        try:
            r = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), timeout=self.timeout,
                              json=self._payload(messages, True, temperature, max_tokens), stream=True)
        except requests.RequestException as e:
            raise LLMError(f"LLM request failed: {e}") from e
        with r:
            if r.status_code != 200:
                raise LLMError(f"LLM returned HTTP {r.status_code}: {r.text[:500]}")
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for choice in chunk.get("choices") or []:
                    delta = (choice.get("delta") or {}).get("content")
                    if delta:
                        yield delta
