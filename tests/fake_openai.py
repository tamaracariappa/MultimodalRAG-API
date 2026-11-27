"""FakeOpenAI (PLAN.md §6.0): replays queued results built from real SDK types and records every
request, so a renamed SDK field breaks these tests instead of production."""

from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from openai.types.responses import (
    ParsedResponse,
    ParsedResponseOutputMessage,
    ParsedResponseOutputText,
    Response,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails
from openai.types.responses.response_usage import (
    InputTokensDetails,
    InputTokensDetailsCacheWriteTokensDetails,
    OutputTokensDetails,
)

RESPONSES_URL = "https://api.openai.com/v1/responses"
SNAPSHOT = "gpt-6-luna-2026-10-14"
VISION_SNAPSHOT = "gpt-6.1-terra-2026-09-30"


class FakeOpenAI:
    """Stands in for openai.OpenAI. Each call pops the next queued result, returning a response or
    raising an exception; `calls` keeps (endpoint, kwargs) for request-shape assertions."""

    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.embeddings = SimpleNamespace(create=partial(self._handle, "embeddings.create"))
        self.responses = SimpleNamespace(
            create=partial(self._handle, "responses.create"),
            parse=partial(self._handle, "responses.parse"),
        )

    def _handle(self, endpoint: str, **kwargs: Any) -> Any:
        self.calls.append((endpoint, kwargs))
        assert self.results, f"unexpected OpenAI call: {endpoint}"
        result = self.results.pop(0)
        if callable(result):  # builds the result from the request, like embed_inputs
            result = result(**kwargs)
        if isinstance(result, BaseException):
            raise result
        return result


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
        model="text-embedding-3-large",
        object="list",
        usage=EmbeddingUsage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
    response._request_id = "req_embedding"
    return response


def embed_inputs(**request: Any) -> CreateEmbeddingResponse:
    """A queued result that answers one embeddings request of any size: one vector per input."""
    return embedding_response(len(request["input"]))


def parsed_response(
    parsed: Any = None,
    *,
    refusal: str | None = None,
    status: str = "completed",
    reason: str | None = None,
    usage: ResponseUsage | None = None,
) -> ParsedResponse:
    """What responses.parse returns; parsed=None models a parse that produced nothing."""
    part = (
        ResponseOutputRefusal(type="refusal", refusal=refusal)
        if refusal
        else ParsedResponseOutputText.model_construct(type="output_text", text="{}", annotations=[], parsed=parsed)
    )
    message = ParsedResponseOutputMessage.model_construct(
        id="msg_1", type="message", role="assistant", status="completed", content=[part]
    )
    return _response(ParsedResponse, message, SNAPSHOT, status, reason, usage)


def text_response(
    text: str = "A bar chart of revenue by year.", *, refusal: str | None = None, usage: ResponseUsage | None = None
) -> Response:
    """What responses.create returns for the vision call."""
    part = (
        ResponseOutputRefusal(type="refusal", refusal=refusal)
        if refusal
        else ResponseOutputText.model_construct(type="output_text", text=text, annotations=[])
    )
    message = ResponseOutputMessage.model_construct(
        id="msg_1", type="message", role="assistant", status="completed", content=[part]
    )
    return _response(Response, message, VISION_SNAPSHOT, "completed", None, usage)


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
