from __future__ import annotations

import json

import pytest
import requests

from nl2sql.demo import DemoClient
from nl2sql.llm import (
    PROVIDERS,
    AnthropicClient,
    LLMError,
    OpenAICompatibleClient,
    build_client,
    parse_json_object,
)
from nl2sql.prompts import OUTPUT_SCHEMA

ANSWER = {"sql": "SELECT 1", "summary": "One.", "chart_type": "table_only", "x_axis": "", "y_axis": "", "title": ""}


class FakeResponse:
    def __init__(self, status: int, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body) if not isinstance(body, str) else body

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.requests.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def openai_body(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


MESSAGES = [{"role": "user", "content": "Question: anything"}]


def test_openai_uses_strict_json_schema():
    session = FakeSession(FakeResponse(200, openai_body(json.dumps(ANSWER))))
    client = OpenAICompatibleClient("gpt-test", api_key="sk-test-123456", session=session)
    assert client.generate("system prompt", MESSAGES, OUTPUT_SCHEMA) == ANSWER
    sent = session.requests[0]
    assert sent["url"] == "https://api.openai.com/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer sk-test-123456"
    assert sent["json"]["messages"][0] == {"role": "system", "content": "system prompt"}
    assert sent["json"]["response_format"]["type"] == "json_schema"
    assert sent["json"]["response_format"]["json_schema"]["strict"] is True


def test_falls_back_when_structured_outputs_are_unsupported():
    session = FakeSession(
        FakeResponse(400, {"error": {"message": "response_format json_schema is not supported"}}),
        FakeResponse(200, openai_body("```json\n" + json.dumps(ANSWER) + "\n```")),
        FakeResponse(200, openai_body(json.dumps(ANSWER))),
    )
    client = OpenAICompatibleClient("local", base_url="http://localhost:11434/v1/", session=session)
    assert client.generate("s", MESSAGES, OUTPUT_SCHEMA) == ANSWER
    assert session.requests[1]["json"]["response_format"] == {"type": "json_object"}
    assert "Authorization" not in session.requests[0]["headers"]
    client.generate("s", MESSAGES, OUTPUT_SCHEMA)  # remembers the working format
    assert session.requests[2]["json"]["response_format"] == {"type": "json_object"}


def test_http_errors_are_explained_and_keys_redacted():
    session = FakeSession(FakeResponse(401, {"error": {"message": "Incorrect API key provided: sk-secret-abcdef"}}))
    client = OpenAICompatibleClient("gpt-test", api_key="sk-secret-abcdef", session=session)
    with pytest.raises(LLMError) as info:
        client.generate("s", MESSAGES, OUTPUT_SCHEMA)
    message = str(info.value)
    assert "401" in message and "check the API key" in message
    assert "sk-secret-abcdef" not in message


def test_network_failures_become_llm_errors():
    session = FakeSession(requests.ConnectionError("boom"), requests.Timeout())
    client = OpenAICompatibleClient("m", base_url="http://localhost:1/v1", session=session, timeout=5)
    with pytest.raises(LLMError, match="Could not reach"):
        client.generate("s", MESSAGES, OUTPUT_SCHEMA)
    with pytest.raises(LLMError, match="within 5s"):
        client.generate("s", MESSAGES, OUTPUT_SCHEMA)


def test_openai_refusal_becomes_a_declined_answer():
    session = FakeSession(FakeResponse(200, {"choices": [{"message": {"content": None, "refusal": "No."}}]}))
    answer = OpenAICompatibleClient("m", api_key="k", session=session).generate("s", MESSAGES, OUTPUT_SCHEMA)
    assert answer["sql"] == "" and "No." in answer["summary"]


def test_anthropic_forces_tool_call_and_reads_its_input():
    body = {"content": [{"type": "text", "text": "Sure."}, {"type": "tool_use", "name": "submit_answer",
                                                             "input": ANSWER}]}
    session = FakeSession(FakeResponse(200, body))
    client = AnthropicClient("claude-test", api_key="ant-key", session=session)
    assert client.generate("system prompt", MESSAGES, OUTPUT_SCHEMA) == ANSWER
    sent = session.requests[0]
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["headers"]["x-api-key"] == "ant-key"
    assert sent["json"]["system"] == "system prompt"
    assert sent["json"]["tool_choice"] == {"type": "tool", "name": "submit_answer"}
    assert sent["json"]["tools"][0]["input_schema"] == OUTPUT_SCHEMA


@pytest.mark.parametrize("text", [
    json.dumps(ANSWER),
    "```json\n" + json.dumps(ANSWER) + "\n```",
    "Here you go:\n" + json.dumps(ANSWER) + "\nHope it helps!",
])
def test_parse_json_object_is_tolerant(text):
    assert parse_json_object(text) == ANSWER


@pytest.mark.parametrize("text", ["no json here", "[1, 2]", "{broken"])
def test_parse_json_object_rejects_garbage(text):
    with pytest.raises(LLMError):
        parse_json_object(text)


def test_build_client():
    assert isinstance(build_client("demo"), DemoClient)
    with pytest.raises(LLMError, match="needs an API key"):
        build_client("openai")
    gemini = build_client("gemini", api_key="g")
    assert isinstance(gemini, OpenAICompatibleClient)
    assert gemini.base_url == PROVIDERS["gemini"].base_url and gemini.model == PROVIDERS["gemini"].default_model
    assert isinstance(build_client("anthropic", api_key="a", model="claude-x"), AnthropicClient)
    assert build_client("ollama").base_url == "http://localhost:11434/v1"
