"""
serving/ollama_client.py
========================
Stage 3: Local Ollama inference layer for Schema-Align SLM (`schema-align-sft:latest`).

Handles:
- Centralized Ollama inference configuration
- Server health & model availability checks (`/api/tags`)
- Reusable ChatML-compatible message formatting
- Deterministic `/api/chat` generation with latency & token counter measurement
- Safe JSON extraction from raw or fenced model responses
- Typed handling of connection, timeout, empty-response, and malformed-payload errors
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise tool-calling assistant. "
    "When the user's request is complete, respond ONLY with a valid JSON object "
    "matching the tool schema — no prose, no markdown fences. "
    "If required information is missing, respond with: "
    '{"error": "missing_info", "detail": "<what is missing>"}'
)


class OllamaError(RuntimeError):
    """Base error for Ollama inference failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server is unreachable or refuses connections."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama HTTP request times out."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the configured model tag is not registered in Ollama."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an empty, error, or malformed response."""


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Centralized, reusable configuration for local Ollama inference."""

    base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    model: str = field(
        default_factory=lambda: os.environ.get("SCHEMA_ALIGN_MODEL", "schema-align-sft:latest")
    )
    temperature: float = 0.0
    seed: int = 42
    num_predict: int = 512
    num_ctx: int = 4096
    timeout_s: float = 120.0
    health_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("OllamaConfig.base_url must be non-empty.")
        if not self.model.strip():
            raise ValueError("OllamaConfig.model must be non-empty.")
        if self.timeout_s <= 0 or self.health_timeout_s <= 0:
            raise ValueError("OllamaConfig timeouts must be positive.")
        if self.num_predict <= 0 or self.num_ctx <= 0:
            raise ValueError("num_predict and num_ctx must be positive integers.")


@dataclass(frozen=True, slots=True)
class OllamaGeneration:
    """Structured result returned by OllamaInferenceClient.generate()."""

    model: str
    raw_text: str
    extracted_json_text: str | None
    latency_ms: float
    eval_count: int = 0
    eval_duration_ns: int = 0
    prompt_eval_count: int = 0
    prompt_eval_duration_ns: int = 0

    @property
    def decode_tokens_per_sec(self) -> float:
        if self.eval_count <= 0 or self.eval_duration_ns <= 0:
            return 0.0
        return round(self.eval_count / float(self.eval_duration_ns) * 1e9, 2)


def format_chat_messages(
    user_prompt: str,
    system_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build ChatML-ready message dicts matching Schema-Align SLM training prompts."""
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string.")

    sys_msg = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt.strip()
    messages: list[dict[str, str]] = []
    if sys_msg:
        messages.append({"role": "system", "content": sys_msg})

    if history:
        for turn in history:
            role = turn.get("role")
            content = turn.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise ValueError(f"Invalid chat history turn: {turn!r}")
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_prompt.strip()})
    return messages


def _strip_markdown_fences(text: str) -> str:
    """Strip outer ```json ... ``` or ``` ... ``` fences if present."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    inner: list[str] = []
    for line in lines[1:]:
        if line.strip().startswith("```"):
            break
        inner.append(line)
    return "\n".join(inner).strip()


def _find_balanced_json_object(text: str) -> str | None:
    """Scan for the first syntactically balanced `{...}` JSON object substring."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1].strip()
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return candidate
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def extract_json_text(raw_text: str) -> str | None:
    """
    Safely extract a JSON object string from an Ollama response.

    - Returns raw trimmed text directly when it parses as a JSON object.
    - Strips markdown code fences or finds the first balanced JSON object when prose wraps JSON.
    - If text looks like malformed/truncated JSON (e.g. starts with `{` after fence stripping),
      returns that candidate string so downstream JSON/Pydantic validation reports the syntax error.
    - Returns None for empty text or plain prose containing no JSON object syntax.
    """
    if not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return stripped
    except json.JSONDecodeError:
        pass

    unfenced = _strip_markdown_fences(stripped)
    if unfenced:
        try:
            parsed = json.loads(unfenced)
            if isinstance(parsed, dict):
                return unfenced
        except json.JSONDecodeError:
            pass

    balanced = _find_balanced_json_object(unfenced)
    if balanced is not None:
        return balanced

    if "{" in unfenced:
        return unfenced[unfenced.find("{") :].strip()
    return None


def _default_get_json(url: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _classify_transport_error(exc: Exception, context: str) -> OllamaError:
    if isinstance(exc, OllamaError):
        return exc
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return OllamaTimeoutError(f"Ollama request timed out during {context}: {exc}")
    if isinstance(exc, urllib.error.URLError):
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return OllamaTimeoutError(f"Ollama request timed out during {context}: {exc.reason}")
        return OllamaConnectionError(f"Failed to connect to Ollama during {context}: {exc.reason}")
    if isinstance(exc, urllib.error.HTTPError):
        return OllamaResponseError(f"Ollama HTTP {exc.code} during {context}: {exc.reason}")
    if isinstance(exc, (http.client.HTTPException, json.JSONDecodeError)):
        return OllamaResponseError(f"Malformed Ollama HTTP/JSON payload during {context}: {exc}")
    if isinstance(exc, OSError):
        return OllamaConnectionError(f"Ollama network error during {context}: {exc}")
    return OllamaResponseError(f"Unexpected Ollama error during {context}: {exc}")


class OllamaInferenceClient:
    """Thin, testable Ollama HTTP client for Schema-Align SLM inference."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        get_json_fn: Callable[[str, float], dict[str, Any]] | None = None,
        post_json_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or OllamaConfig()
        self._get_json = get_json_fn or _default_get_json
        self._post_json = post_json_fn or _default_post_json

    @property
    def tags_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/api/tags"

    @property
    def chat_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/api/chat"

    def list_models(self) -> list[str]:
        """Return installed Ollama model names from GET /api/tags."""
        try:
            data = self._get_json(self.tags_url, self.config.health_timeout_s)
        except Exception as exc:
            raise _classify_transport_error(exc, "/api/tags") from exc

        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise OllamaResponseError(f"Malformed /api/tags response: {data!r}")

        return [
            str(entry["name"])
            for entry in data["models"]
            if isinstance(entry, dict) and entry.get("name")
        ]

    def is_running(self) -> bool:
        """Return True if the Ollama server responds cleanly to /api/tags."""
        try:
            self.list_models()
            return True
        except OllamaError:
            return False

    def is_model_available(self, model: str | None = None) -> bool:
        """Return True if Ollama is running and the specified model tag is installed."""
        target = model or self.config.model
        try:
            installed = self.list_models()
        except OllamaError:
            return False
        return self._matches_installed_model(target, installed)

    def ensure_model_available(self, model: str | None = None) -> list[str]:
        """Verify Ollama reachability and presence of the target model tag."""
        target = model or self.config.model
        installed = self.list_models()
        if not self._matches_installed_model(target, installed):
            raise OllamaModelNotFoundError(
                f"Ollama model {target!r} is not installed. Available models: {installed}"
            )
        return installed

    @staticmethod
    def _matches_installed_model(target: str, installed: list[str]) -> bool:
        if target in installed:
            return True
        if ":" not in target and f"{target}:latest" in installed:
            return True
        return False

    def build_chat_payload(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        options_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the /api/chat JSON payload using centralized OllamaConfig."""
        options: dict[str, Any] = {
            "temperature": float(self.config.temperature),
            "seed": int(self.config.seed),
            "num_predict": int(self.config.num_predict),
            "num_ctx": int(self.config.num_ctx),
        }
        if options_override:
            options.update(options_override)

        return {
            "model": model or self.config.model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "options": options,
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        options_override: dict[str, Any] | None = None,
    ) -> OllamaGeneration:
        """Run non-streaming Ollama /api/chat generation and measure latency."""
        if not messages:
            raise ValueError("messages must not be empty.")

        target_model = model or self.config.model
        payload = self.build_chat_payload(
            messages,
            model=target_model,
            options_override=options_override,
        )

        t0 = time.perf_counter()
        try:
            resp = self._post_json(self.chat_url, payload, self.config.timeout_s)
        except Exception as exc:
            raise _classify_transport_error(exc, "/api/chat") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not isinstance(resp, dict):
            raise OllamaResponseError(
                f"Expected JSON object from /api/chat, got {type(resp).__name__}."
            )
        if resp.get("error"):
            raise OllamaResponseError(f"Ollama returned error: {resp['error']}")

        msg = resp.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise OllamaResponseError(f"Malformed Ollama response missing message.content: {resp!r}")

        raw_text = msg["content"].strip()
        if not raw_text:
            raise OllamaResponseError("Ollama returned an empty response.")

        return OllamaGeneration(
            model=target_model,
            raw_text=raw_text,
            extracted_json_text=extract_json_text(raw_text),
            latency_ms=latency_ms,
            eval_count=int(resp.get("eval_count") or 0),
            eval_duration_ns=int(resp.get("eval_duration") or 0),
            prompt_eval_count=int(resp.get("prompt_eval_count") or 0),
            prompt_eval_duration_ns=int(resp.get("prompt_eval_duration") or 0),
        )

    def generate_from_prompt(
        self,
        user_prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        options_override: dict[str, Any] | None = None,
    ) -> OllamaGeneration:
        """Convenience wrapper combining prompt formatting and generation."""
        messages = format_chat_messages(user_prompt, system_prompt=system_prompt)
        return self.generate(messages, model=model, options_override=options_override)
