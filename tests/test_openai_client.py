"""AIClient: request shapes, exactly one ledger row per call, error mapping (500) and the JSONL
fallback. FakeOpenAI answers every call; nothing leaves the machine."""

import logging

import openai
import pytest
from bson import json_util
from pymongo.errors import ServerSelectionTimeoutError

from app.errors import UpstreamUnavailableError
from app.rag.openai_client import VISION_PROMPT, AIClient
from app.rag.usage import USAGE_TOKEN_FIELDS, UsageContext
from app.storage.mongo_store import MongoStore
from factories import make_settings
from fake_openai import (
    VISION_SNAPSHOT,
    FakeOpenAI,
    embedding_response,
    response_usage,
    status_error,
    text_response,
    timeout_error,
)

ATTRIBUTION = {"project_id": "acme", "source_id": "doc-1", "request_id": "b7e04c1f", "job_id": "9b2d4e6f", "client_tag": "pytest"}
SUCCESS = {"status": "success", "error_type": None, "http_status": None, "error_message": None}
WORKED_EXAMPLE = {"input_tokens": 7421, "cached_input_tokens": 1024, "output_tokens": 1630, "reasoning_tokens": 1102, "total_tokens": 9051}
WORKED_EXAMPLE_COST = 0.0145982  # gpt-6.1-terra: 6,397 x 1.00 + 1,024 x 0.05 + 1,630 x 5.00 per 1M


@pytest.fixture
def make(tmp_path):
    """Settings with a private fallback file; keyword arguments override."""

    def build(**overrides):
        return make_settings(tmp_path / "uploads", **{"usage_fallback_path": tmp_path / "logs" / "usage.jsonl", **overrides})

    return build


@pytest.fixture
def settings(make):
    return make()


@pytest.fixture
def store(db):
    return MongoStore(db)


def build(settings, store, *results):
    fake = FakeOpenAI(*results)
    return AIClient(settings, store, fake), fake


def tokens(**counts):
    return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | counts


def only_row(db):
    """The single ledger row, without the per-call _id, ts, day and latency_ms (checked here)."""
    [row] = db.api_usage.find()
    assert row["day"] == row["ts"].date().isoformat()
    assert isinstance(row["latency_ms"], int) and row["latency_ms"] >= 0
    return {name: value for name, value in row.items() if name not in {"_id", "ts", "day", "latency_ms"}}


def refuse_insert(record):
    raise ServerSelectionTimeoutError("no servers available")


# --- the five operations: request shape and ledger row ---


def test_embed_sends_1536_float_vectors_and_logs_one_row(settings, store, db):
    ai, fake = build(settings, store, embedding_response(2, prompt_tokens=12))
    ctx = UsageContext(**ATTRIBUTION)

    vectors = ai.embed(["alpha", "beta"], ctx=ctx)

    assert [len(vector) for vector in vectors] == [1536, 1536]
    assert fake.calls == [
        (
            "embeddings.create",
            {"model": "text-embedding-3-small", "input": ["alpha", "beta"], "dimensions": 1536, "encoding_format": "float"},
        )
    ]
    assert only_row(db) == {
        "environment": "test",
        "operation": "embedding",
        "model": "text-embedding-3-small",
        "model_snapshot": "text-embedding-3-small",
        **SUCCESS,
        **tokens(input_tokens=12, total_tokens=12),
        "items": 2,
        "estimated_cost_usd": 0.00000024,  # 12 tokens x $0.02 per 1M
        "pricing_version": "2026-11-26",
        **ATTRIBUTION,
        "openai_request_id": "req_embedding",
    }
    assert [record["operation"] for record in ctx.records] == ["embedding"]


def test_embed_sends_at_most_128_inputs_per_request(settings, store, db):
    ai, fake = build(settings, store, embedding_response(128), embedding_response(2))
    assert len(ai.embed([f"text {n}" for n in range(130)], ctx=UsageContext())) == 130
    assert [len(kwargs["input"]) for _, kwargs in fake.calls] == [128, 2]
    assert sorted(row["items"] for row in db.api_usage.find()) == [2, 128]


def test_embed_rejects_vectors_of_the_wrong_length_after_logging_them(settings, store, db):
    ai, _ = build(settings, store, embedding_response(dimensions=3072, prompt_tokens=4))
    with pytest.raises(UpstreamUnavailableError):
        ai.embed(["x"], ctx=UsageContext())
    row = only_row(db)
    assert (row["status"], row["error_type"], row["input_tokens"]) == ("error", "dimension_mismatch", 4)


@pytest.mark.parametrize(("effort", "reasoning"), [(None, {}), ("low", {"reasoning": {"effort": "low"}})], ids=["no-effort", "effort"])
def test_summarize_figure_request_and_row(make, store, db, effort, reasoning):
    usage = response_usage(2_000, cached=0, cache_write=1_000, ttl=(600, 400), output_tokens=300, reasoning=0)
    ai, fake = build(make(vision_reasoning_effort=effort), store, text_response(" A bar chart. ", usage=usage))

    summary = ai.summarize_figure("data:image/webp;base64,AAAA", "Figure 2: Revenue", ctx=UsageContext(**ATTRIBUTION))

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
    assert only_row(db) == {
        "environment": "test",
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
        **ATTRIBUTION,
        "openai_request_id": "req_response",
    }


# --- failures ---


@pytest.mark.parametrize(
    ("error", "error_type", "http_status", "message", "openai_request_id"),
    [
        (status_error(openai.RateLimitError, 429), "RateLimitError", 429, "Rate limit reached.", "req_failed"),
        (status_error(openai.AuthenticationError, 401, "Bad key."), "AuthenticationError", 401, "Bad key.", "req_failed"),
        (timeout_error(), "APITimeoutError", None, "Request timed out.", None),
    ],
    ids=["rate-limit", "authentication", "timeout"],
)
def test_sdk_errors_log_zero_tokens_and_raise_500(settings, store, db, error, error_type, http_status, message, openai_request_id):
    ai, _ = build(settings, store, error)

    with pytest.raises(UpstreamUnavailableError) as raised:
        ai.ocr_page("data:image/png;base64,AA", ctx=UsageContext())

    assert raised.value.__cause__ is error  # the original SDK exception travels with the 500
    assert (raised.value.status_code, raised.value.code, raised.value.headers) == (500, "upstream_unavailable", None)
    row = only_row(db)
    assert (row["status"], row["error_type"], row["http_status"]) == ("error", error_type, http_status)
    assert (row["error_message"], row["openai_request_id"]) == (message, openai_request_id)
    assert {name: row[name] for name in USAGE_TOKEN_FIELDS} == tokens()
    assert row["estimated_cost_usd"] == 0


def test_error_messages_are_redacted_flattened_and_capped(settings, store, db):
    noisy = "Incorrect API key provided: sk-proj-abc123********wxyz.\n" + "detail " * 100
    ai, _ = build(settings, store, status_error(openai.AuthenticationError, 401, noisy))
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_figure("data:image/png;base64,AA", "", ctx=UsageContext())
    message = only_row(db)["error_message"]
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
def test_unusable_vision_responses_are_billed_errors(settings, store, db, result, error_type):
    ai, _ = build(settings, store, result)
    with pytest.raises(UpstreamUnavailableError):
        ai.summarize_figure("data:image/png;base64,AA", "", ctx=UsageContext())
    row = only_row(db)
    # The real usage is logged: these calls were billed.
    assert (row["status"], row["error_type"]) == ("error", error_type)
    assert ({name: row[name] for name in USAGE_TOKEN_FIELDS}, row["estimated_cost_usd"]) == (
        tokens(**WORKED_EXAMPLE),
        WORKED_EXAMPLE_COST,
    )


# --- ledger outages ---


def test_a_ledger_outage_appends_the_row_to_jsonl_and_returns_the_paid_result(settings, store, monkeypatch, caplog):
    monkeypatch.setattr(store, "insert_usage", refuse_insert)
    ai, _ = build(settings, store, text_response("A diagram."))
    ctx = UsageContext(request_id="r1")

    with caplog.at_level(logging.ERROR, logger="app.rag.usage"):
        assert ai.summarize_figure("data:image/png;base64,AA", "", ctx=ctx) == "A diagram."

    [line] = settings.usage_fallback_path.read_text(encoding="utf-8").splitlines()
    saved = json_util.loads(line)
    assert saved["_id"] == ctx.records[0]["_id"]  # replaying with mongoimport cannot double-count
    assert (saved["operation"], saved["request_id"], saved["input_tokens"], saved["estimated_cost_usd"]) == (
        "vision_summary",
        "r1",
        7421,
        WORKED_EXAMPLE_COST,
    )
    assert "api_usage insert failed (ServerSelectionTimeoutError)" in caplog.text


def test_a_ledger_outage_never_hides_the_upstream_error(settings, store, monkeypatch):
    monkeypatch.setattr(store, "insert_usage", refuse_insert)
    error = timeout_error()
    ai, _ = build(settings, store, error)

    with pytest.raises(UpstreamUnavailableError) as raised:
        ai.embed(["x"], ctx=UsageContext())

    assert raised.value.__cause__ is error
    assert json_util.loads(settings.usage_fallback_path.read_text(encoding="utf-8"))["error_type"] == "APITimeoutError"


def test_an_unwritable_fallback_file_is_logged_not_raised(make, store, monkeypatch, caplog, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(store, "insert_usage", refuse_insert)
    ai, _ = build(make(usage_fallback_path=blocker / "usage.jsonl"), store, embedding_response())

    assert len(ai.embed(["x"], ctx=UsageContext())) == 1
    assert "fallback write failed" in caplog.text


# --- keys and wiring ---


@pytest.mark.parametrize(
    "call",
    [
        lambda ai, ctx: ai.embed(["x"], ctx=ctx),
        lambda ai, ctx: ai.summarize_figure("data:image/png;base64,AA", "", ctx=ctx),
        lambda ai, ctx: ai.ocr_page("data:image/png;base64,AA", ctx=ctx),
    ],
    ids=["embed", "summarize_figure", "ocr_page"],
)
def test_without_a_key_every_call_fails_with_500_before_any_network(settings, store, db, call):
    ai = AIClient(settings, store)  # TEST_VALUES: openai_api_key=""

    with pytest.raises(UpstreamUnavailableError) as raised:
        call(ai, UsageContext())

    assert (raised.value.status_code, raised.value.headers) == (500, None)
    assert db.api_usage.count_documents({}) == 0  # nothing was sent, so nothing was billed


def test_a_key_builds_one_sdk_client_with_explicit_retries_and_timeout(make, store):
    ai = AIClient(make(openai_api_key="sk-test-not-a-real-key"), store)
    assert isinstance(ai._client, openai.OpenAI)
    assert (ai._client.max_retries, ai._client.timeout) == (3, 120)


def test_the_app_wires_the_ai_client_and_renders_upstream_errors_as_500(make_client, fake_openai, db):
    client = make_client()
    fake_openai.results.append(embedding_response())
    client.app.state.ai_client.embed(["x"], ctx=UsageContext(client_tag="wiring"))
    assert db.api_usage.count_documents({"client_tag": "wiring"}) == 1

    def upstream_down() -> None:
        raise UpstreamUnavailableError()

    client.app.add_api_route("/upstream-probe", upstream_down)
    response = client.get("/upstream-probe")
    assert (response.status_code, response.json()["error"]["code"]) == (500, "upstream_unavailable")
    assert "Retry-After" not in response.headers
