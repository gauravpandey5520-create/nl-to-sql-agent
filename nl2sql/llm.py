"""LLM provider adapters that return structured JSON.

Two small HTTP adapters cover most providers without pulling in several SDKs:

* ``OpenAICompatibleClient`` - OpenAI, Google Gemini (OpenAI-compatible endpoint), Ollama, Groq,
  OpenRouter, LM Studio, vLLM, ... Uses strict JSON-schema structured outputs and automatically
  falls back to JSON mode (and then plain text) for servers that do not support them.
* ``AnthropicClient`` - Claude via the Messages API, forcing a tool call whose input schema is the
  answer schema, which yields schema-shaped JSON.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from .demo import DemoClient


class LLMError(RuntimeError):
    """Any failure talking to the model provider (network, auth, quota, malformed output)."""


class LLMHTTPError(LLMError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class LLMClient(Protocol):
    name: str

    def generate(self, system: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer as a JSON object matching ``schema``."""
        ...


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    kind: str  # "openai" (OpenAI-compatible), "anthropic" or "demo"
    default_model: str
    base_url: str
    key_env: tuple[str, ...]
    needs_key: bool
    help: str


PROVIDERS: dict[str, Provider] = {
    p.key: p
    for p in (
        Provider("demo", "Demo mode (no API key)", "demo", "scripted", "", (), False,
                 "Replays curated answers for the sample questions on the sample database - "
                 "including one deliberate mistake that the agent self-corrects and one prompt-injection "
                 "attack that the guardrails block. Pick a real provider to ask anything."),
        Provider("openai", "OpenAI", "openai", "gpt-5-mini", "https://api.openai.com/v1",
                 ("OPENAI_API_KEY",), True, "Uses structured outputs (strict JSON schema)."),
        Provider("anthropic", "Anthropic Claude", "anthropic", "claude-sonnet-4-5", "https://api.anthropic.com/v1",
                 ("ANTHROPIC_API_KEY",), True, "Uses a forced tool call for schema-shaped output."),
        Provider("gemini", "Google Gemini", "openai", "gemini-2.5-flash",
                 "https://generativelanguage.googleapis.com/v1beta/openai",
                 ("GEMINI_API_KEY", "GOOGLE_API_KEY"), True,
                 "Free API keys are available from Google AI Studio."),
        Provider("ollama", "Ollama (local model)", "openai", "qwen2.5-coder:7b", "http://localhost:11434/v1",
                 ("OLLAMA_API_KEY",), False, "Runs fully offline - start Ollama and pull the model first."),
        Provider("custom", "Other OpenAI-compatible API", "openai", "", "",
                 ("OPENAI_COMPATIBLE_API_KEY",), False,
                 "Groq, OpenRouter, Together, LM Studio, vLLM, ... - set the base URL and model."),
    )
}

_SECRET_PATTERNS = re.compile(r"(sk-[A-Za-z0-9_\-*]{4,}|AIza[0-9A-Za-z_\-]{10,}|gsk_[A-Za-z0-9]{10,})")
_HTTP_HINTS = {
    400: "the request was rejected",
    401: "authentication failed - check the API key",
    403: "access denied for this key or model",
    404: "model or endpoint not found - check the model name and base URL",
    408: "the request timed out",
    422: "the request was rejected",
    429: "rate limit or quota exceeded - wait a moment or check your plan/billing",
    500: "the provider had an internal error - try again",
    503: "the provider is overloaded or unavailable - try again shortly",
}


def _redact(text: str, api_key: str | None) -> str:
    if api_key:
        text = text.replace(api_key, "***")
    return _SECRET_PATTERNS.sub("***", text)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating Markdown code fences and surrounding prose."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text or "", flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("The model did not return JSON.") from None
        try:
            value = json.loads(cleaned[start: end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"The model returned malformed JSON ({exc.msg}).") from None
    if not isinstance(value, dict):
        raise LLMError("The model returned JSON, but not an object.")
    return value


class _HTTPClient:
    def __init__(self, *, api_key: str | None, timeout: float, session: requests.Session | None):
        self.api_key = api_key or None
        self.timeout = timeout
        self.session = session or requests.Session()

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.session.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.Timeout:
            raise LLMError(f"The model provider did not answer within {self.timeout:g}s.") from None
        except requests.RequestException as exc:
            raise LLMError(
                f"Could not reach the model provider at {url.split('?')[0]} ({type(exc).__name__})."
            ) from None
        if response.status_code >= 400:
            detail = ""
            try:
                body = response.json()
                error = body.get("error") if isinstance(body, dict) else None
                if isinstance(error, dict):
                    detail = str(error.get("message") or "")
                elif isinstance(error, str):
                    detail = error
                elif isinstance(body, dict):
                    detail = str(body.get("message") or "")
            except ValueError:
                detail = response.text[:300]
            hint = _HTTP_HINTS.get(response.status_code, "request failed")
            message = f"Model provider error {response.status_code}: {hint}. {detail}".strip()
            raise LLMHTTPError(response.status_code, _redact(message, self.api_key))
        try:
            data = response.json()
        except ValueError:
            raise LLMError("The model provider returned a response that is not JSON.") from None
        if not isinstance(data, dict):
            raise LLMError("Unexpected response shape from the model provider.")
        return data


class OpenAICompatibleClient(_HTTPClient):
    """Chat Completions API with strict JSON-schema output (graceful fallbacks for other servers)."""

    _FORMATS: tuple[str, ...] = ("json_schema", "json_object", "none")

    def __init__(self, model: str, *, api_key: str | None = None, base_url: str = "https://api.openai.com/v1",
                 timeout: float = 90.0, session: requests.Session | None = None, name: str = "openai"):
        super().__init__(api_key=api_key, timeout=timeout, session=session)
        if not model:
            raise LLMError("Choose a model name.")
        if not base_url:
            raise LLMError("Set the API base URL.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.name = name
        self._format_index = 0

    def _response_format(self, kind: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        if kind == "json_schema":
            return {"type": "json_schema", "json_schema": {"name": "sql_answer", "strict": True, "schema": schema}}
        if kind == "json_object":
            return {"type": "json_object"}
        return None

    def generate(self, system: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        base = {"model": self.model, "messages": [{"role": "system", "content": system}, *messages]}
        for index in range(self._format_index, len(self._FORMATS)):
            payload = dict(base)
            response_format = self._response_format(self._FORMATS[index], schema)
            if response_format:
                payload["response_format"] = response_format
            try:
                data = self._post(f"{self.base_url}/chat/completions", headers, payload)
            except LLMHTTPError as exc:
                unsupported = re.search(r"response_format|json_schema|json_object|structured|schema", str(exc), re.I)
                if exc.status in (400, 422) and unsupported and index < len(self._FORMATS) - 1:
                    continue
                raise
            self._format_index = index  # remember what this server supports
            return self._extract(data)
        raise LLMError("The model provider rejected every response format.")

    @staticmethod
    def _extract(data: dict[str, Any]) -> dict[str, Any]:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("Unexpected response shape from the model provider.") from None
        if message.get("refusal"):
            return {"sql": "", "summary": f"The model declined: {message['refusal']}", "chart_type": "table_only"}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not content:
            raise LLMError("The model returned an empty answer.")
        return parse_json_object(content)


class AnthropicClient(_HTTPClient):
    """Claude Messages API; a forced tool call returns input that follows the answer schema."""

    def __init__(self, model: str, *, api_key: str | None, base_url: str = "https://api.anthropic.com/v1",
                 timeout: float = 90.0, session: requests.Session | None = None, max_tokens: int = 2048):
        super().__init__(api_key=api_key, timeout=timeout, session=session)
        if not model:
            raise LLMError("Choose a model name.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.name = "anthropic"

    def generate(self, system: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": self.api_key or "",
        }
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "tools": [{
                "name": "submit_answer",
                "description": "Submit the SQL query, explanation and chart settings for the question.",
                "input_schema": schema,
            }],
            "tool_choice": {"type": "tool", "name": "submit_answer"},
        }
        data = self._post(f"{self.base_url}/messages", headers, payload)
        blocks = data.get("content") or []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
                return block["input"]
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        if text:
            return parse_json_object(text)
        raise LLMError("The model returned an empty answer.")


def build_client(provider_key: str, *, model: str = "", api_key: str | None = None, base_url: str = "",
                 timeout: float = 90.0, session: requests.Session | None = None) -> LLMClient:
    """Create the client for a provider from ``PROVIDERS`` (falls back to its default model/base URL)."""
    provider = PROVIDERS.get(provider_key)
    if provider is None:
        raise LLMError(f"Unknown provider: {provider_key}")
    if provider.kind == "demo":
        return DemoClient()
    if provider.needs_key and not api_key:
        env = " or ".join(provider.key_env)
        raise LLMError(f"{provider.label} needs an API key - paste it in the sidebar or set {env}.")
    model = model.strip() or provider.default_model
    base_url = base_url.strip() or provider.base_url
    if provider.kind == "anthropic":
        return AnthropicClient(model, api_key=api_key, base_url=base_url, timeout=timeout, session=session)
    return OpenAICompatibleClient(model, api_key=api_key, base_url=base_url, timeout=timeout, session=session,
                                  name=provider.key)
