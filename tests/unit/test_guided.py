"""The local model's answers as JSON: its endpoint, unusable answers, failed calls; no server."""
import asyncio
from types import SimpleNamespace
from typing import Any

import httpx2
import litellm
import pytest
from litellm.exceptions import BadRequestError
from openai import APIError

from api.inference import guided

SCHEMA = {"type": "object", "properties": {"track": {"type": "string"}}, "required": ["track"]}


def test_rejected_schema_moves_into_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the server rejects the schema, the request is repeated with the schema in a system message."""
    # Every request the function sends to LiteLLM, in order.
    requests: list[dict[str, Any]] = []

    async def answer(**request: Any) -> SimpleNamespace:
        """A model server that answers 400 to a schema and fenced JSON to a plain request."""
        requests.append(request)
        if "response_format" in request:
            raise BadRequestError("response_format is not supported", model="stub", llm_provider="openai")
        # Only the fields the function reads: the first choice's message and finish_reason.
        message = SimpleNamespace(content='```json\n{"track": "kb"}\n```')
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    # The function reaches LiteLLM through acompletion, so no server is needed.
    monkeypatch.setattr(litellm, "acompletion", answer)
    messages = [{"role": "user", "content": "what are the terms of the loan?"}]

    # The second answer is parsed without its ```json fence.
    assert asyncio.run(guided.ask_model_for_json(messages, SCHEMA)) == {"track": "kb"}
    # The second request puts the schema into a system message before the
    # client's messages, which stay as they were.
    schema_prompt = requests[1]["messages"][0]
    assert schema_prompt["role"] == "system" and '"track"' in schema_prompt["content"]
    assert requests[1]["messages"][1:] == messages


def test_answer_cut_at_the_token_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An answer the server stopped at max_tokens raises AnswerCutOffError, not a JSON error."""
    async def answer(**request: Any) -> SimpleNamespace:
        """A model server that runs out of tokens before the JSON starts."""
        message = SimpleNamespace(content="")
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")])

    monkeypatch.setattr(litellm, "acompletion", answer)
    with pytest.raises(guided.AnswerCutOffError):
        asyncio.run(guided.ask_model_for_json([{"role": "user", "content": "hi"}], SCHEMA, max_tokens=32))


@pytest.mark.parametrize(("content", "error_message"), [
    ("Sorry, I can't help with that.", "not JSON"),
    ('["kb"]', "not an object"),
])
def test_unusable_answer_raises(content: str, error_message: str) -> None:
    """An answer without a JSON object raises ValueError, which says what is wrong with it."""
    with pytest.raises(ValueError, match=error_message):
        guided.parse_json_object(content)


@pytest.mark.parametrize(("base_url", "configured_type", "server_type"), [
    # The default ports of the servers.
    ("http://127.0.0.1:11434/v1", "", "ollama"),
    ("http://127.0.0.1:1234/v1", "", "lmstudio"),
    ("http://127.0.0.1:8000/v1", "", "vllm"),
    ("http://127.0.0.1:8081/v1", "", "llama.cpp"),
    # The setting wins over the port.
    ("http://127.0.0.1:8000/v1", "ollama", "ollama"),
])
def test_server_type_comes_from_the_setting_or_the_port(
    monkeypatch: pytest.MonkeyPatch, base_url: str, configured_type: str, server_type: str
) -> None:
    """LLM_LOCAL_SERVER_TYPE names the server's software; without it the port of the address does."""
    monkeypatch.setenv("LLM_LOCAL_BASE_URL", base_url)
    monkeypatch.setenv("LLM_LOCAL_SERVER_TYPE", configured_type)
    assert guided.read_model_endpoint().server_type == server_type


def test_unknown_server_type_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server we have no request format for raises an error that names the setting."""
    monkeypatch.setenv("LLM_LOCAL_SERVER_TYPE", "tgi")
    with pytest.raises(ValueError, match="LLM_LOCAL_SERVER_TYPE='tgi'"):
        guided.read_model_endpoint()


# LiteLLM's own type definitions cause this warning on its first request.
@pytest.mark.filterwarnings("ignore:Item:UserWarning")
def test_dead_server_fails_the_call_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused connection raises after one attempt: failover belongs to the provider pool."""
    requested_urls: list[str] = []

    def refuse_connection(request: httpx2.Request) -> httpx2.Response:
        """Fail as a server that isn't running."""
        requested_urls.append(str(request.url))
        raise httpx2.ConnectError("connection refused", request=request)

    monkeypatch.setenv("LLM_LOCAL_BASE_URL", "http://dead-server/v1")
    monkeypatch.setenv("LLM_LOCAL_MODEL", "stub")
    monkeypatch.setenv("LLM_LOCAL_SERVER_TYPE", "llama.cpp")
    # LiteLLM sends its requests through this client instead of its own.
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(refuse_connection))
    monkeypatch.setattr(litellm, "aclient_session", http_client)
    # LiteLLM has several error types for a lost connection; all of them are APIErrors.
    with pytest.raises(APIError, match="Connection error"):
        asyncio.run(guided.ask_model_for_json([{"role": "user", "content": "hi"}], SCHEMA))
    assert requested_urls == ["http://dead-server/v1/chat/completions"]
