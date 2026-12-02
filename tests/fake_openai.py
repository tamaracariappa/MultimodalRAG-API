"""FakeOpenAI (PLAN.md §6.0): replays queued results built from real SDK types and records every
request, so a renamed SDK field breaks these tests instead of production."""

import threading
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from openai.types.responses import (
    Response,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from openai.types.responses.response_usage import (
    InputTokensDetails,
    InputTokensDetailsCacheWriteTokensDetails,
    OutputTokensDetails,
)

RESPONSES_URL = "https://api.openai.com/v1/responses"
VISION_SNAPSHOT = "gpt-6.1-terra-2026-09-30"
SUMMARY_SNAPSHOT = "gpt-4o-mini-2024-07-18"
SUMMARY = (
    "Quarterly report: revenue grew in every region, led by Europe. A revenue-by-region table "
    "and two figures, a checker pattern and quarterly revenue bars, support the results."
)


@dataclass(frozen=True)
class Routed:
    endpoint: str
    result: Any


def on(endpoint: str, result: Any) -> Routed:
    """Queue `result` (an exception or a callable, which fit any endpoint) for `endpoint` only."""
    return Routed(endpoint, result)


class FakeOpenAI:
    """Stands in for openai.OpenAI. Each call takes the first queued result its endpoint can
    answer, returning a response or raising an exception: a response type of another endpoint,
    or a result routed with `on`, waits for its own calls, so calls running at the same time
    stay deterministic. `calls` keeps (endpoint, kwargs) for request-shape assertions."""

    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()
        self.embeddings = SimpleNamespace(create=partial(self._handle, "embeddings.create"))
        self.responses = SimpleNamespace(create=partial(self._handle, "responses.create"))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=partial(self._handle, "chat.completions.create")))

    def _handle(self, endpoint: str, **kwargs: Any) -> Any:
        with self._lock:
            self.calls.append((endpoint, kwargs))
            index = next((i for i, result in enumerate(self.results) if _endpoint(result) in (None, endpoint)), None)
            assert index is not None, f"unexpected OpenAI call: {endpoint}"
            result = self.results.pop(index)
        if isinstance(result, Routed):
            result = result.result
        if callable(result):  # builds the result from the request, like embed_inputs; unlocked, so it may wait
            result = result(**kwargs)
        if isinstance(result, BaseException):
            raise result
        return result


def _endpoint(result: Any) -> str | None:
    """The endpoint a queued result answers; None for any (an exception or a callable)."""
    if isinstance(result, Routed):
        return result.endpoint
    if result is embed_inputs:
        return "embeddings.create"
    types = ((CreateEmbeddingResponse, "embeddings.create"), (Response, "responses.create"), (ChatCompletion, "chat.completions.create"))
    return next((endpoint for cls, endpoint in types if isinstance(result, cls)), None)


def response_usage(
    input_tokens: int = 7421,
    *,
    cached: int = 1024,
    cache_write: int = 0,
    ttl: tuple[int, int] | None = None,
    output_tokens: int = 1630,
    reasoning: int = 1102,
) -> ResponseUsage:
    """Validated rather than model_construct-ed, so a renamed usage field fails here.
    `ttl` is the (30 m, 12 h) cache-write split; the defaults are the §3.6 worked example."""
    split = None if ttl is None else InputTokensDetailsCacheWriteTokensDetails(ttl_30m_tokens=ttl[0], ttl_12h_tokens=ttl[1])
    return ResponseUsage(
        input_tokens=input_tokens,
        input_tokens_details=InputTokensDetails(
            cached_tokens=cached, cache_write_tokens=cache_write, cache_write_tokens_details=split
        ),
        output_tokens=output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning),
        total_tokens=input_tokens + output_tokens,
    )


def embedding_response(count: int = 1, *, dimensions: int = 1536, prompt_tokens: int = 8) -> CreateEmbeddingResponse:
    response = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1] * dimensions, index=index, object="embedding") for index in range(count)],
        model="text-embedding-3-small",
        object="list",
        usage=EmbeddingUsage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
    response._request_id = "req_embedding"
    return response


def embed_inputs(**request: Any) -> CreateEmbeddingResponse:
    """A queued result that answers one embeddings request of any size: one vector per input."""
    return embedding_response(len(request["input"]))


def text_response(
    text: str = "A bar chart of revenue by year.",
    *,
    refusal: str | None = None,
    status: str = "completed",
    reason: str | None = None,
    usage: ResponseUsage | None = None,
) -> Response:
    """What responses.create returns for a vision or OCR call."""
    part = (
        ResponseOutputRefusal(type="refusal", refusal=refusal)
        if refusal
        else ResponseOutputText.model_construct(type="output_text", text=text, annotations=[])
    )
    message = ResponseOutputMessage.model_construct(
        id="msg_1", type="message", role="assistant", status="completed", content=[part]
    )
    return _response(Response, message, VISION_SNAPSHOT, status, reason, usage)


def chat_response(
    text: str | None = SUMMARY,
    *,
    refusal: str | None = None,
    prompt_tokens: int = 1200,
    cached: int = 200,
    completion_tokens: int = 150,
) -> ChatCompletion:
    """What chat.completions.create returns for a document summary; validated, so a renamed SDK
    field fails here."""
    message = ChatCompletionMessage(role="assistant", content=text, refusal=refusal)
    response = ChatCompletion(
        id="chatcmpl_1",
        object="chat.completion",
        created=1764547200,
        model=SUMMARY_SNAPSHOT,
        choices=[Choice(index=0, finish_reason="stop", message=message)],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
        ),
    )
    response._request_id = "req_chat"
    return response


def _response(
    cls: type[Response], message: Any, model: str, status: str, reason: str | None, usage: ResponseUsage | None
) -> Any:
    response = cls.model_construct(
        id="resp_1",
        object="response",
        model=model,
        status=status,
        incomplete_details=IncompleteDetails(reason=reason) if reason else None,
        output=[message],
        usage=usage or response_usage(),
    )
    response._request_id = "req_response"
    return response


def status_error(cls: type[openai.APIStatusError], status: int, message: str = "Rate limit reached.") -> openai.APIStatusError:
    """An SDK HTTP error as the client raises it once its own retries are spent."""
    request = httpx2.Request("POST", RESPONSES_URL)
    response = httpx2.Response(status, request=request, headers={"x-request-id": "req_failed"})
    return cls(f"Error code: {status}", response=response, body={"message": message, "type": "error", "code": None})


def timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx2.Request("POST", RESPONSES_URL))
