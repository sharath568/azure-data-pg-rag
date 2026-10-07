"""Answer questions with Azure OpenAI chat, grounded in retrieved chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import httpx

from pgrag.config import ConfigError, Settings
from pgrag.db import SearchResult

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages you are given. "
    "Cite the passages you used with their numbers in square brackets, like [1] or [2][3]. "
    "If the passages do not contain the answer, say you could not find it in the documents. "
    "Do not make up facts, numbers or sources. Keep answers short and plain."
)
NO_CONTEXT_ANSWER = "I couldn't find anything relevant in the ingested documents."
MAX_PASSAGE_CHARS = 2000


class ChatError(RuntimeError):
    """Raised when the chat completion call fails."""


@dataclass(frozen=True)
class Answer:
    """A grounded answer plus the passages it was built from."""

    text: str
    sources: list[SearchResult] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


def build_messages(question: str, passages: Sequence[SearchResult]) -> list[dict[str, str]]:
    """Chat messages with numbered context passages ``[1]..[n]``.

    Long passages are truncated so a single huge chunk cannot blow the
    context window (or the bill).
    """
    blocks = []
    for i, p in enumerate(passages, start=1):
        content = p.content
        if len(content) > MAX_PASSAGE_CHARS:
            content = content[:MAX_PASSAGE_CHARS] + " ..."
        blocks.append(f"[{i}] source: {p.source}\n{content}")
    context = "\n\n".join(blocks)
    user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def format_sources(passages: Sequence[SearchResult]) -> list[str]:
    """``[n] source`` lines matching the numbers used in the prompt."""
    return [f"[{i}] {p.source}" for i, p in enumerate(passages, start=1)]


class AzureOpenAIChat:
    """Minimal Azure OpenAI chat completions client (REST, api-key auth)."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str = "gpt-4.1-mini",
        api_version: str = "2024-10-21",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not endpoint or not api_key or not deployment:
            raise ConfigError("Azure OpenAI endpoint, API key and chat deployment are required")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.deployment = deployment
        self.api_version = api_version
        self._client = client or httpx.Client(timeout=timeout)

    @classmethod
    def from_settings(
        cls, settings: Settings, client: httpx.Client | None = None
    ) -> AzureOpenAIChat:
        """Build from :class:`~pgrag.config.Settings`, or raise ConfigError."""
        if not settings.has_azure_chat:
            raise ConfigError(
                "pgrag ask needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and "
                "AZURE_OPENAI_CHAT_DEPLOYMENT"
            )
        return cls(
            endpoint=settings.azure_endpoint or "",
            api_key=settings.azure_api_key or "",
            deployment=settings.azure_chat_deployment,
            api_version=settings.azure_api_version,
            client=client,
        )

    @property
    def url(self) -> str:
        """Chat completions URL for this deployment (without query string)."""
        return f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions"

    def complete(
        self, messages: list[dict[str, str]], max_tokens: int = 500, temperature: float = 0.1
    ) -> tuple[str, int, int]:
        """Send messages, return ``(text, prompt_tokens, completion_tokens)``."""
        try:
            resp = self._client.post(
                self.url,
                params={"api-version": self.api_version},
                headers={"api-key": self.api_key, "content-type": "application/json"},
                json={"messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            )
        except httpx.TransportError as exc:
            raise ChatError(f"Azure OpenAI chat request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ChatError(f"Azure OpenAI chat returned {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatError("unexpected chat completion response shape") from exc
        usage = body.get("usage", {})
        return (
            text.strip(),
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )


def answer_question(
    chat: AzureOpenAIChat, question: str, passages: Sequence[SearchResult], max_tokens: int = 500
) -> Answer:
    """Ask the model, grounded in ``passages``. Skips the call if there are none."""
    if not passages:
        return Answer(text=NO_CONTEXT_ANSWER, sources=[])
    text, p_tokens, c_tokens = chat.complete(build_messages(question, passages), max_tokens)
    return Answer(
        text=text, sources=list(passages), prompt_tokens=p_tokens, completion_tokens=c_tokens
    )
