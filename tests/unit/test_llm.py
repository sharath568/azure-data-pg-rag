from __future__ import annotations

import json

import httpx
import pytest

from pgrag.config import ConfigError, Settings
from pgrag.db import SearchResult
from pgrag.llm import (
    MAX_PASSAGE_CHARS,
    NO_CONTEXT_ANSWER,
    AzureOpenAIChat,
    ChatError,
    answer_question,
    build_messages,
    format_sources,
)

ENDPOINT = "https://unit-test.openai.azure.com"


def passage(i: int, text: str = "some text", source: str | None = None) -> SearchResult:
    return SearchResult(
        chunk_id=i,
        document_id=i,
        content=text,
        metadata={"source": source or f"doc{i}.md"},
        score=1.0 / i,
    )


def chat_with(handler) -> AzureOpenAIChat:  # type: ignore[no-untyped-def]
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return AzureOpenAIChat(ENDPOINT, "key", client=client)


def test_build_messages_numbers_passages_and_includes_question() -> None:
    msgs = build_messages("What is RRF?", [passage(1, "alpha"), passage(2, "beta")])
    assert msgs[0]["role"] == "system"
    assert "[1]" in msgs[0]["content"]  # citation instructions
    user = msgs[1]["content"]
    assert "[1] source: doc1.md\nalpha" in user
    assert "[2] source: doc2.md\nbeta" in user
    assert user.rstrip().endswith("Question: What is RRF?")


def test_build_messages_truncates_long_passages() -> None:
    msgs = build_messages("q", [passage(1, "x" * (MAX_PASSAGE_CHARS + 500))])
    assert "x" * (MAX_PASSAGE_CHARS + 1) not in msgs[1]["content"]
    assert " ..." in msgs[1]["content"]


def test_format_sources_matches_prompt_numbers() -> None:
    assert format_sources([passage(1, source="a.md"), passage(2, source="b.md")]) == [
        "[1] a.md",
        "[2] b.md",
    ]


def test_source_falls_back_to_document_id() -> None:
    r = SearchResult(chunk_id=1, document_id=9, content="", metadata={}, score=0)
    assert r.source == "document:9"


def test_chat_request_shape_and_answer() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": " Use RRF [1]. "}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 8},
            },
        )

    ans = answer_question(chat_with(handler), "q?", [passage(1)])
    assert ans.text == "Use RRF [1]."
    assert (ans.prompt_tokens, ans.completion_tokens) == (120, 8)
    assert len(ans.sources) == 1
    req = seen[0]
    assert req.url.path == "/openai/deployments/gpt-4.1-mini/chat/completions"
    assert req.headers["api-key"] == "key"
    body = json.loads(req.content)
    assert body["max_tokens"] == 500
    assert body["messages"][1]["content"].endswith("Question: q?")


def test_no_passages_means_no_api_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("should not call the API without context")

    ans = answer_question(chat_with(handler), "q", [])
    assert ans.text == NO_CONTEXT_ANSWER
    assert ans.sources == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="oops"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"nope": True}),
    ],
)
def test_chat_errors_raise_chat_error(response: httpx.Response) -> None:
    with pytest.raises(ChatError):
        chat_with(lambda _req: response).complete([{"role": "user", "content": "x"}])


def test_chat_transport_error_raises_chat_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(ChatError, match="failed"):
        chat_with(handler).complete([{"role": "user", "content": "x"}])


def test_from_settings_requires_azure_config() -> None:
    with pytest.raises(ConfigError):
        AzureOpenAIChat.from_settings(Settings.from_env({}))
    chat = AzureOpenAIChat.from_settings(
        Settings.from_env(
            {
                "AZURE_OPENAI_ENDPOINT": ENDPOINT + "/",
                "AZURE_OPENAI_API_KEY": "k",
                "AZURE_OPENAI_CHAT_DEPLOYMENT": "chat",
            }
        )
    )
    assert chat.url == f"{ENDPOINT}/openai/deployments/chat/chat/completions"
