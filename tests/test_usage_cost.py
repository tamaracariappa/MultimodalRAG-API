"""Cost formula, prices, the OpenAI startup checks, the per-job usage block and how buffered
api_usage rows are saved (MongoDB, else the JSONL fallback)."""

import logging

import pytest
from bson import ObjectId, json_util
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

from app.config import Settings
from app.rag.usage import DEFAULT_PRICES, USAGE_TOKEN_FIELDS, append_fallback, estimate_cost, price_table, save_usage, usage_block
from factories import make_settings

LUNA = DEFAULT_PRICES["gpt-6-luna"]
# §3.6 cache-write vectors: gpt-6-luna, 10,000 input of which 2,000 cached and 4,000 written, 500 output.
CACHE_WRITE = {"input_tokens": 10_000, "cached_input_tokens": 2_000, "cache_write_tokens": 4_000, "output_tokens": 500}


def tokens(**counts: int) -> dict[str, int]:
    return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | counts


# --- cost (every branch of estimate_cost) ---


def test_worked_example():
    counts = tokens(input_tokens=7421, cached_input_tokens=1024, output_tokens=1630, reasoning_tokens=1102, total_tokens=9051)
    assert estimate_cost(counts, LUNA) == 0.00146494


@pytest.mark.parametrize(
    ("ttl_split", "expected"),
    [
        ({"cache_write_30m_tokens": 4_000}, 0.00117),
        ({"cache_write_12h_tokens": 4_000}, 0.00167),
        ({}, 0.00117),
        ({"cache_write_12h_tokens": 1_000}, 0.001295),
    ],
    ids=["30m-ttl", "12h-ttl", "no-ttl-details-at-30m-rate", "partial-ttl-details-remainder-at-30m-rate"],
)
def test_cache_writes(ttl_split, expected):
    assert estimate_cost(tokens(**CACHE_WRITE, **ttl_split), LUNA) == expected


def test_cached_only_input():
    assert estimate_cost(tokens(input_tokens=1_000, cached_input_tokens=1_000, total_tokens=1_000), LUNA) == 0.00001


def test_embeddings_bill_input_only():
    embedding = DEFAULT_PRICES["text-embedding-3-large"]
    assert estimate_cost(tokens(input_tokens=1_000, total_tokens=1_000), embedding) == 0.00013


def test_reasoning_tokens_are_never_billed_twice():
    counts = tokens(input_tokens=1_000, output_tokens=2_000, total_tokens=3_000)
    assert estimate_cost(counts | {"reasoning_tokens": 1_500}, LUNA) == estimate_cost(counts, LUNA) == 0.0011


def test_inconsistent_counts_never_bill_negative_tokens():
    assert estimate_cost(tokens(input_tokens=100, cached_input_tokens=150), LUNA) == 0.0000015


# --- prices ---


def test_a_pricing_override_defaults_its_cache_writes_from_its_input(tmp_path):
    settings = make_settings(tmp_path, openai_pricing_json='{"gpt-6-luna": {"input": 0.2, "cached_input": 0.02, "output": 1.0}}')
    luna = settings.prices["gpt-6-luna"]
    assert (luna.cache_write_30m, luna.cache_write_12h) == pytest.approx((0.25, 0.5))
    assert settings.prices["gpt-6.1-terra"] == DEFAULT_PRICES["gpt-6.1-terra"]
    # 4,000 x 0.2 + 2,000 x 0.02 + 4,000 x 0.25 + 500 x 1.0 = 2,340 per 1M
    assert estimate_cost(tokens(**CACHE_WRITE), luna) == 0.00234


def test_a_pricing_override_keeps_explicit_cache_write_rates():
    rates = '{"gpt-7": {"input": 2, "cached_input": 0.2, "cache_write_30m": 3, "cache_write_12h": 4, "output": 8}}'
    price = price_table(rates)["gpt-7"]
    assert (price.cache_write_30m, price.cache_write_12h) == (3, 4)


def test_a_new_model_starts_once_it_has_a_price(tmp_path):
    rates = '{"gpt-7": {"input": 2, "cached_input": 0.2, "output": 8}}'
    assert make_settings(tmp_path, ocr_model="gpt-7", openai_pricing_json=rates).prices["gpt-7"].input == 2


def test_the_summary_model_is_gpt_4o_mini_at_its_list_price(tmp_path):
    settings = make_settings(tmp_path)
    assert (settings.summary_model, settings.summary_temperature, settings.summary_max_input_chars) == ("gpt-4o-mini", 0.3, 32000)
    price = settings.prices["gpt-4o-mini"]
    assert (price.input, price.cached_input, price.output) == (0.15, 0.075, 0.60)
    # 1,000 uncached x 0.15 + 200 cached x 0.075 + 150 x 0.60 = 255 per 1M
    assert estimate_cost(tokens(input_tokens=1200, cached_input_tokens=200, output_tokens=150), price) == 0.000255


@pytest.mark.parametrize("field", ["embedding_model", "vision_model", "ocr_model", "summary_model"])
def test_a_configured_model_without_a_price_fails_startup(tmp_path, field):
    with pytest.raises(ValidationError, match="no price for model"):
        make_settings(tmp_path, **{field: "gpt-unpriced"})


@pytest.mark.parametrize(
    "pricing_json",
    [
        "{not json",
        '{"gpt-6-luna": {"cached_input": 0.01, "output": 0.5}}',
        '{"gpt-6-luna": {"input": 0.1, "output": 0.5}}',
        '{"gpt-6-luna": {"input": -1, "cached_input": 0, "output": 0}}',
        '{"gpt-6-luna": {"input": 0.1, "cached_input": 0.01, "output": 0.5, "typo": 1}}',
    ],
    ids=["invalid-json", "no-input-rate", "no-cached-rate", "negative-rate", "unknown-rate"],
)
def test_malformed_pricing_json_fails_startup(tmp_path, pricing_json):
    with pytest.raises(ValidationError):
        make_settings(tmp_path, openai_pricing_json=pricing_json)


# --- OPENAI_API_KEY and empty variables ---


@pytest.mark.parametrize("app_env", ["dev", "test"])
def test_an_empty_openai_key_is_allowed_outside_prod(tmp_path, app_env):
    assert make_settings(tmp_path, app_env=app_env, openai_api_key="").openai_api_key == ""


def test_prod_refuses_to_start_without_an_openai_key(tmp_path):
    with pytest.raises(ValidationError, match="OPENAI_API_KEY is required"):
        make_settings(tmp_path, app_env="prod", openai_api_key="")
    assert make_settings(tmp_path, app_env="prod", openai_api_key="sk-test").app_env == "prod"


def test_empty_values_in_an_env_file_mean_defaults(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MONGODB_URI=mongodb://offline.invalid\n"
        "VISION_REASONING_EFFORT=\nOPENAI_PRICING_JSON=\nOPENAI_TIMEOUT_S=\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert (settings.vision_reasoning_effort, settings.openai_pricing_json, settings.openai_timeout_s) == ("minimal", "", 120)


def test_worker_defaults(tmp_path):
    settings = make_settings(tmp_path)
    assert (settings.bullmq_concurrency, settings.job_timeout_s, settings.tenant_db_prefix) == (1, 300.0, "DOCUMENTATION_")
    with pytest.raises(ValidationError):
        make_settings(tmp_path, bullmq_concurrency=17)
    with pytest.raises(ValidationError):
        make_settings(tmp_path, job_timeout_s=0)


# --- the per-job usage block ---


def row(operation, status="success", cost=0.0, **counts):
    return {"operation": operation, "status": status, "estimated_cost_usd": cost, **tokens(**counts)}


def test_the_usage_block_sums_one_jobs_rows_in_total_and_per_operation():
    records = [
        row("embedding", cost=0.00013, input_tokens=1_000, total_tokens=1_000),
        row("embedding", cost=0.00026, input_tokens=2_000, total_tokens=2_000),
        row("vision_summary", status="error"),
    ]
    embedding = {"calls": 2, "errors": 0, **tokens(input_tokens=3_000, total_tokens=3_000), "estimated_cost_usd": 0.00039}
    vision = {"calls": 1, "errors": 1, **tokens(), "estimated_cost_usd": 0.0}
    assert usage_block(records) == {
        "calls": 3,
        "errors": 1,
        **tokens(input_tokens=3_000, total_tokens=3_000),
        "estimated_cost_usd": 0.00039,
        "by_operation": {"embedding": embedding, "vision_summary": vision},
    }
    assert usage_block([]) == {"estimated_cost_usd": 0, "by_operation": {}}


# --- saving buffered rows ---


def ledger_rows():
    return [{"_id": ObjectId(), "operation": "embedding", "status": "success"}, {"_id": ObjectId(), "operation": "summary", "status": "error"}]


def test_rows_are_saved_in_one_insert_many(tmp_path):
    batches = []
    rows = ledger_rows()
    save_usage(rows, batches.append, tmp_path / "usage.jsonl")
    assert batches == [rows] and not (tmp_path / "usage.jsonl").exists()


def test_no_rows_means_no_insert_and_no_file(tmp_path):
    def refuse(rows):
        raise AssertionError("insert_many([]) raises in pymongo")

    save_usage([], refuse, tmp_path / "usage.jsonl")
    append_fallback([], tmp_path / "usage.jsonl")
    assert not (tmp_path / "usage.jsonl").exists()


def test_a_refused_insert_appends_the_rows_to_the_jsonl_fallback_with_their_ids(tmp_path, caplog):
    def down(rows):
        raise ServerSelectionTimeoutError("no servers available")

    rows = ledger_rows()
    fallback = tmp_path / "logs" / "usage.jsonl"
    with caplog.at_level(logging.ERROR, logger="app.rag.usage"):
        save_usage(rows, down, fallback)
    saved = [json_util.loads(line) for line in fallback.read_text(encoding="utf-8").splitlines()]
    assert saved == rows  # same _id: a replay with mongoimport never counts a row twice
    assert "api_usage insert failed (ServerSelectionTimeoutError); appending 2 rows" in caplog.text


def test_an_unwritable_fallback_file_is_logged_not_raised(tmp_path, caplog):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="app.rag.usage"):
        append_fallback(ledger_rows(), blocker / "usage.jsonl")
    assert "fallback write failed" in caplog.text
