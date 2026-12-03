"""AIClient: request shapes, exactly one buffered ledger row per call, error mapping (429 vs the
rest) and the document summary. FakeOpenAI answers every call; nothing leaves the machine."""

import openai
import pytest

from app.errors import RateLimitExceededError, UpstreamUnavailableError
from app.rag.openai_client import SUMMARY_PROMPT, SUMMARY_SYSTEM, VISION_PROMPT, AIClient
from app.rag.usage import USAGE_TOKEN_FIELDS, UsageContext
from factories import make_settings
from fake_openai import (
    SUMMARY,
    SUMMARY_SNAPSHOT,
    VISION_SNAPSHOT,
    FakeOpenAI,
    chat_response,
    embedding_response,
    response_usage,
    status_error,
    text_response,
    timeout_error,
)

CONTEXT = {"tenant_id": "acme", "document_id": "doc-1", "job_id": "9b2d4e6f", "client_tag": "pytest"}
ATTRIBUTION = {"tenantId": "acme", "documentId": "doc-1", "job_id": "9b2d4e6f", "client_tag": "pytest"}
SUCCESS = {"status": "success", "error_type": None, "http_status": None, "error_message": None}
WORKED_EXAMPLE = {"input_tokens": 7421, "cached_input_tokens": 1024, "output_tokens": 1630, "reasoning_tokens": 1102, "total_tokens": 9051}
WORKED_EXAMPLE_COST = 0.0145982  # gpt-6.1-terra: 6,397 x 1.00 + 1,024 x 0.05 + 1,630 x 5.00 per 1M
# Every api_usage row carries at least these (the partner's cost tracking reads them).
REQUIRED_FIELDS = {
    "tenantId",
    "documentId",
    "model",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "date",
    "operation",
    "estimated_cost_usd",
    "status",
    "ts",
}


@pytest.fixture
def make(tmp_path):
    """Settings; keyword arguments override."""

    def build(**overrides):
        return make_settings(tmp_path / "uploads", **overrides)

    return build


@pytest.fixture
def settings(make):
    return make()


def build(settings, *results):
    fake = FakeOpenAI(*results)
    return AIClient(settings, fake), fake


def tokens(**counts):
    return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | counts


def only_row(ctx):
    """The single buffered row, without the per-call _id, ts, date and latency_ms (checked here)."""
    [row] = ctx.records
    assert REQUIRED_FIELDS <= row.keys()
    assert row["date"] == row["ts"].date().isoformat() and row["ts"].tzinfo is not None
    assert isinstance(row["latency_ms"], int) and row["latency_ms"] >= 0
    return {name: value for name, value in row.items() if name not in {"_id", "ts", "date", "latency_ms"}}


# --- request shapes and ledger rows ---


def test_embed_sends_1536_float_vectors_and_buffers_one_row(settings):
    ai, fake = build(settings, embedding_response(2, prompt_tokens=12))
    ctx = UsageContext(**CONTEXT)

    vectors = ai.embed(["alpha", "beta"], ctx=ctx)

    assert [len(vector) for vector in vectors] == [1536, 1536]
    assert fake.calls == [
        (
            "embeddings.create",
            {"model": "text-embedding-3-small", "input": ["alpha", "beta"], "dimensions": 1536, "encoding_format": "float"},
        )
    ]
    assert only_row(ctx) == {
        "environment": "test",
        **ATTRIBUTION,
        "operation": "embedding",
        "model": "text-embedding-3-small",
        "model_snapshot": "text-embedding-3-small",
        **SUCCESS,
        **tokens(input_tokens=12, total_tokens=12),
        "items": 2,
        "estimated_cost_usd": 0.00000024,  # 12 tokens x $0.02 per 1M
        "pricing_version": "2026-11-26",
        "openai_request_id": "req_embedding",
    }


def test_embed_sends_at_most_128_inputs_per_request(settings):
    ai, fake = build(settings, embedding_response(128), embedding_response(2))
    ctx = UsageContext()
    assert len(ai.embed([f"text {n}" for n in range(130)], ctx=ctx)) == 130
    assert [len(kwargs["input"]) for _, kwargs in fake.calls] == [128, 2]
    assert [row["items"] for row in ctx.records] == [128, 2]


def test_embed_rejects_vectors_of_the_wrong_length_after_recording_them(settings):
    ai, _ = build(settings, embedding_response(dimensions=3072, prompt_tokens=4))
    ctx = UsageContext()
    with pytest.raises(UpstreamUnavailableError):
        ai.embed(["x"], ctx=ctx)
    row = only_row(ctx)
    assert (row["status"], row["error_type"], row["input_tokens"]) == ("error", "dimension_mismatch", 4)


@pytest.mark.parametrize(
    ("overrides", "reasoning"),
    [
        ({}, {"reasoning": {"effort": "minimal"}}),
        ({"vision_reasoning_effort": None}, {}),
        ({"vision_reasoning_effort": "low"}, {"reasoning": {"effort": "low"}}),
    ],
    ids=["default-minimal", "no-effort", "effort"],
)
def test_summarize_figure_request_and_row(make, monkeypatch, overrides, reasoning):
    monkeypatch.delenv("VISION_REASONING_EFFORT", raising=False)  # the code default, not the shell's
    usage = response_usage(2_000, cached=0, cache_write=1_000, ttl=(600, 400), output_tokens=300, reasoning=0)
    ai, fake = build(make(**overrides), text_response(" A bar chart. ", usage=usage))
    ctx = UsageContext(**CONTEXT)

    summary = ai.summarize_figure("data:image/webp;base64,AAAA", "Figure 2: Revenue", ctx=ctx)

    assert summary == "A bar chart."
    content = [
        {"type": "input_text", "text": VISION_PROMPT.format(caption="Figure 2: Revenue")},
        {"type": "input_image", "image_url": "data:image/webp;base64,AAAA", "detail": "high"},
    ]
    assert fake.calls == [
        (
            "responses.create",
            {
                "model": "gpt-6.1-terra",
                "input": [{"role": "user", "content": content}],
                "store": False,
                "max_output_tokens": 2000,
                **reasoning,
            },
        )
    ]
    # 1,000 uncached x 1.00 + 600 x 1.25 (30 m write) + 400 x 2.50 (12 h write) + 300 x 5.00 = 4,250 per 1M
    assert only_row(ctx) == {
        "environment": "test",
        **ATTRIBUTION,
        "operation": "vision_summary",
        "model": "gpt-6.1-terra",
        "model_snapshot": VISION_SNAPSHOT,
        **SUCCESS,
        **tokens(
            input_tokens=2_000,
            cache_write_tokens=1_000,
            cache_write_30m_tokens=600,
            cache_write_12h_tokens=400,
            output_tokens=300,
            total_tokens=2_300,
        ),
        "items": 1,
        "estimated_cost_usd": 0.00425,
        "pricing_version": "2026-11-26",
        "openai_request_id": "req_response",
    }


# --- the document summary ---


def test_summarize_document_uses_chat_completions_with_the_summary_prompt(settings):
    ai, fake = build(settings, chat_response(f"  {SUMMARY}\n"))
    ctx = UsageContext(**CONTEXT)

    assert ai.summarize_document("Revenue grew in Europe.", ctx=ctx) == SUMMARY

    assert fake.calls == [
        (
            "chat.completions.create",
            {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content": SUMMARY_PROMPT + "Revenue grew in Europe."},
                ],
                "temperature": 0.3,
            },
        )
    ]
    assert SUMMARY_SYSTEM == "You summarize documents clearly and concisely. Output only the summary — no preamble."
    assert SUMMARY_PROMPT == (
        "Create a concise, information-dense summary that captures the main ideas, key points, and "
        "important keywords from the document.\n\nDocument content:\n"
    )
    # gpt-4o-mini: 1,000 uncached x 0.15 + 200 cached x 0.075 + 150 x 0.60 = 255 per 1M
    assert only_row(ctx) == {
        "environment": "test",
        **ATTRIBUTION,
        "operation": "summary",
        "model": "gpt-4o-mini",
        "model_snapshot": SUMMARY_SNAPSHOT,
        **SUCCESS,
        **tokens(input_tokens=1200, cached_input_tokens=200, output_tokens=150, total_tokens=1350),
        "items": 1,
        "estimated_cost_usd": 0.000255,
        "pricing_version": "2026-11-26",
        "openai_request_id": "req_chat",
    }


def test_a_huge_document_is_cut_to_summary_max_input_chars(make):
    ai, fake = build(make(summary_max_input_chars=1000, summary_model="gpt-6-luna", summary_temperature=0.0), chat_response())
    ai.summarize_document("x" * 5000, ctx=UsageContext())
    request = fake.calls[0][1]
    assert request["messages"][1]["content"] == SUMMARY_PROMPT + "x" * 1000
    assert (request["model"], request["temperature"]) == ("gpt-6-luna", 0.0)


@pytest.mark.parametrize(
    ("result", "error_type"),
    [(chat_response("   "), "parse_error"), (chat_response(None), "parse_error"), (chat_response(None, refusal="No."), "refusal")],
    ids=["blank", "no-content", "refusal"],
)
def test_an_unusable_summary_is_a_billed_error(settings, result, error_type):
    ai, _ = build(settings, result)
    ctx = UsageContext()
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_document("text", ctx=ctx)
    row = only_row(ctx)
    assert (row["status"], row["error_type"], row["input_tokens"]) == ("error", error_type, 1200)


def test_a_summary_without_choices_is_a_parse_error(settings):
    empty = chat_response().model_copy(update={"choices": []})
    ai, _ = build(settings, empty)
    ctx = UsageContext()
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_document("text", ctx=ctx)
    assert only_row(ctx)["error_type"] == "parse_error"


# --- failures ---


def test_a_429_that_survives_the_sdk_retries_raises_rate_limit_exceeded(settings):
    error = status_error(openai.RateLimitError, 429)
    ai, _ = build(settings, error)
    ctx = UsageContext()

    with pytest.raises(RateLimitExceededError) as raised:
        ai.embed(["x"], ctx=ctx)

    assert raised.value.__cause__ is error
    assert (raised.value.status_code, raised.value.code) == (503, "rate_limited")  # transient: never a skip
    row = only_row(ctx)
    assert (row["status"], row["error_type"], row["http_status"]) == ("error", "RateLimitError", 429)
    assert (row["error_message"], row["openai_request_id"], row["estimated_cost_usd"]) == ("Rate limit reached.", "req_failed", 0)


@pytest.mark.parametrize(
    ("error", "error_type", "http_status", "message", "openai_request_id"),
    [
        (status_error(openai.AuthenticationError, 401, "Bad key."), "AuthenticationError", 401, "Bad key.", "req_failed"),
        (status_error(openai.InternalServerError, 500, "Boom."), "InternalServerError", 500, "Boom.", "req_failed"),
        (timeout_error(), "APITimeoutError", None, "Request timed out.", None),
    ],
    ids=["authentication", "server-error", "timeout"],
)
def test_other_sdk_errors_record_zero_tokens_and_raise_upstream_unavailable(settings, error, error_type, http_status, message, openai_request_id):
    ai, _ = build(settings, error)
    ctx = UsageContext()

    with pytest.raises(UpstreamUnavailableError) as raised:
        ai.ocr_page("data:image/png;base64,AA", ctx=ctx)

    assert raised.value.__cause__ is error  # the original SDK exception travels with ours
    assert not isinstance(raised.value, RateLimitExceededError)
    assert (raised.value.status_code, raised.value.code) == (500, "upstream_unavailable")
    row = only_row(ctx)
    assert (row["status"], row["error_type"], row["http_status"]) == ("error", error_type, http_status)
    assert (row["error_message"], row["openai_request_id"]) == (message, openai_request_id)
    assert {name: row[name] for name in USAGE_TOKEN_FIELDS} == tokens()
    assert row["estimated_cost_usd"] == 0


def test_error_messages_are_redacted_flattened_and_capped(settings):
    noisy = "Incorrect API key provided: sk-proj-abc123********wxyz.\n" + "detail " * 100
    ai, _ = build(settings, status_error(openai.AuthenticationError, 401, noisy))
    ctx = UsageContext()
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_figure("data:image/png;base64,AA", "", ctx=ctx)
    message = only_row(ctx)["error_message"]
    assert message.startswith("Incorrect API key provided: sk-[redacted]. detail detail")
    assert len(message) == 300 and "\n" not in message


@pytest.mark.parametrize(
    ("result", "error_type"),
    [
        (text_response(status="incomplete", reason="max_output_tokens"), "incomplete:max_output_tokens"),
        (text_response(status="failed"), "failed"),
        (text_response("  "), "parse_error"),
        (text_response(refusal="No."), "refusal"),
    ],
    ids=["incomplete", "failed", "empty-text", "refusal"],
)
def test_unusable_vision_responses_are_billed_errors(settings, result, error_type):
    ai, _ = build(settings, result)
    ctx = UsageContext()
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_figure("data:image/png;base64,AA", "", ctx=ctx)
    row = only_row(ctx)
    # The real usage is recorded: these calls were billed.
    assert (row["status"], row["error_type"]) == ("error", error_type)
    assert ({name: row[name] for name in USAGE_TOKEN_FIELDS}, row["estimated_cost_usd"]) == (
        tokens(**WORKED_EXAMPLE),
        WORKED_EXAMPLE_COST,
    )


# --- keys and wiring ---


@pytest.mark.parametrize(
    "call",
    [
        lambda ai, ctx: ai.embed(["x"], ctx=ctx),
        lambda ai, ctx: ai.summarize_figure("data:image/png;base64,AA", "", ctx=ctx),
        lambda ai, ctx: ai.ocr_page("data:image/png;base64,AA", ctx=ctx),
        lambda ai, ctx: ai.summarize_document("text", ctx=ctx),
    ],
    ids=["embed", "summarize_figure", "ocr_page", "summarize_document"],
)
def test_without_a_key_every_call_fails_before_any_network(settings, call):
    ai = AIClient(settings)  # TEST_VALUES: openai_api_key=""
    ctx = UsageContext()

    with pytest.raises(UpstreamUnavailableError):
        call(ai, ctx)

    assert ctx.records == []  # nothing was sent, so nothing was billed


def test_a_key_builds_one_sdk_client_with_explicit_retries_and_timeout(make):
    ai = AIClient(make(openai_api_key="sk-test-not-a-real-key"))
    assert isinstance(ai._client, openai.OpenAI)
    assert (ai._client.max_retries, ai._client.timeout) == (3, 120)
