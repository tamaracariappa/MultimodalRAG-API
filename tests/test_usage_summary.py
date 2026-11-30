"""GET /api/v1/usage/summary over seeded ledger rows, and the per-ingest `usage` block."""

from datetime import UTC, datetime, timedelta

import pytest

from app.rag.usage import USAGE_TOKEN_FIELDS, usage_block
from factories import INGEST_HEADERS

URL = "/api/v1/usage/summary"
LUNA, TERRA, EMBEDDING = "gpt-6-luna", "gpt-6.1-terra", "text-embedding-3-large"
ZERO = {"calls": 0, "errors": 0, **dict.fromkeys(USAGE_TOKEN_FIELDS, 0), "estimated_cost_usd": 0.0}
BREAKDOWNS = ("operation", "model", "environment", "client_tag", "day")


def ledger_row(day, operation, model, environment, client_tag, *, cost, status="success", project_id="demo", **counts):
    """An api_usage row as AIClient writes it (§3.6), trimmed to the fields the roll-ups read."""
    return {
        "ts": datetime.fromisoformat(f"{day}T12:00:00+00:00"),
        "day": day,
        "environment": environment,
        "operation": operation,
        "model": model,
        "status": status,
        **dict.fromkeys(USAGE_TOKEN_FIELDS, 0),
        **counts,
        "estimated_cost_usd": cost,
        "project_id": project_id,
        "client_tag": client_tag,
    }


SEEDED = [
    ledger_row("2026-10-31", "ocr", LUNA, "dev", "postman", cost=1.0, input_tokens=1, total_tokens=1),  # before start
    ledger_row("2026-11-01", "embedding", EMBEDDING, "dev", "postman", cost=0.00013, input_tokens=1_000, total_tokens=1_000),
    ledger_row(
        "2026-11-01", "ocr", LUNA, "dev", "postman", cost=0.00146494,
        input_tokens=7_421, cached_input_tokens=1_024, output_tokens=1_630, reasoning_tokens=1_102, total_tokens=9_051,
    ),
    ledger_row(
        "2026-11-02", "ocr", LUNA, "dev", "eval", status="error", cost=0.0023,
        input_tokens=3_000, output_tokens=4_000, reasoning_tokens=3_900, total_tokens=7_000,
    ),
    ledger_row(
        "2026-11-02", "vision_summary", TERRA, "test", "pytest-live", cost=0.00425,
        input_tokens=2_000, cache_write_tokens=1_000, cache_write_30m_tokens=600, cache_write_12h_tokens=400,
        output_tokens=300, total_tokens=2_300,
    ),
    ledger_row(
        "2026-11-03", "ocr", LUNA, "prod", None, project_id="other", cost=0.0011,
        input_tokens=1_000, output_tokens=2_000, reasoning_tokens=1_500, total_tokens=3_000,
    ),
    ledger_row("2026-11-04", "ocr", LUNA, "dev", "postman", cost=1.0, input_tokens=1, total_tokens=1),  # after end
]  # fmt: skip
RANGE = "start=2026-11-01&end=2026-11-03"


@pytest.fixture
def seeded(db):
    db.api_usage.insert_many([dict(row) for row in SEEDED])


def summary(client, query=""):
    response = client.get(f"{URL}?{query}", headers=INGEST_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def brief(rows):
    return [(row["key"], row["calls"], row["errors"], row["estimated_cost_usd"]) for row in rows]


# --- summary ---


def test_totals_and_every_breakdown_are_exact(client, seeded):
    body = summary(client, RANGE)

    assert (body["start"], body["end"]) == ("2026-11-01", "2026-11-03")
    assert body["filters"] == {"project_id": None, "environment": None, "operation": None, "client_tag": None}
    assert body["totals"] == {
        "calls": 5,
        "errors": 1,
        "input_tokens": 14_421,
        "cached_input_tokens": 1_024,
        "cache_write_tokens": 1_000,
        "cache_write_30m_tokens": 600,
        "cache_write_12h_tokens": 400,
        "output_tokens": 7_930,
        "reasoning_tokens": 6_502,
        "total_tokens": 22_351,
        "estimated_cost_usd": 0.00924494,
    }
    assert brief(body["by_operation"]) == [
        ("embedding", 1, 0, 0.00013),
        ("ocr", 3, 1, 0.00486494),
        ("vision_summary", 1, 0, 0.00425),
    ]
    assert brief(body["by_model"]) == [(LUNA, 3, 1, 0.00486494), (TERRA, 1, 0, 0.00425), (EMBEDDING, 1, 0, 0.00013)]
    assert brief(body["by_environment"]) == [("dev", 3, 1, 0.00389494), ("prod", 1, 0, 0.0011), ("test", 1, 0, 0.00425)]
    assert brief(body["by_client_tag"]) == [
        ("eval", 1, 1, 0.0023),
        ("postman", 2, 0, 0.00159494),
        ("pytest-live", 1, 0, 0.00425),
        (None, 1, 0, 0.0011),  # untagged traffic sorts last
    ]
    assert brief(body["by_day"]) == [("2026-11-01", 2, 0, 0.00159494), ("2026-11-02", 2, 1, 0.00655), ("2026-11-03", 1, 0, 0.0011)]
    # Breakdown rows carry every metric of totals.
    assert body["by_operation"][0] == ZERO | {
        "key": "embedding",
        "calls": 1,
        "input_tokens": 1_000,
        "total_tokens": 1_000,
        "estimated_cost_usd": 0.00013,
    }


@pytest.mark.parametrize(
    ("query", "calls", "cost"),
    [
        ("environment=dev", 3, 0.00389494),
        ("operation=ocr", 3, 0.00486494),
        ("client_tag=postman", 2, 0.00159494),
        ("project_id=other", 1, 0.0011),
        ("environment=dev&operation=ocr", 2, 0.00376494),
    ],
)
def test_filters_narrow_the_match(client, seeded, query, calls, cost):
    body = summary(client, f"{RANGE}&{query}")
    assert (body["totals"]["calls"], body["totals"]["estimated_cost_usd"]) == (calls, cost)
    for pair in query.split("&"):
        name, value = pair.split("=")
        assert body["filters"][name] == value


def test_the_default_window_is_the_last_30_days_up_to_today(client, db):
    today = datetime.now(UTC).date()
    db.api_usage.insert_many(
        [ledger_row((today - timedelta(days=age)).isoformat(), "ocr", LUNA, "dev", "postman", cost=0.001) for age in (0, 29, 30)]
    )
    body = summary(client)
    assert (body["start"], body["end"]) == ((today - timedelta(days=29)).isoformat(), today.isoformat())
    assert body["totals"]["calls"] == 2


def test_a_lone_end_gets_a_30_day_window(client):
    assert summary(client, "end=2026-11-03")["start"] == "2026-10-05"


def test_a_full_366_day_range_is_accepted(client):
    assert summary(client, "start=2024-01-01&end=2024-12-31")["end"] == "2024-12-31"


def test_an_empty_range_is_all_zeros(client):
    body = summary(client, RANGE)
    assert body["totals"] == ZERO
    assert all(body[f"by_{name}"] == [] for name in BREAKDOWNS)


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ("start=2026-12-01&end=2026-11-01", "start"),
        ("start=2025-01-01&end=2026-01-02", "end"),  # 367 days
        ("start=2026-13-01", "start"),
        ("operation=answer", "operation"),  # retrieval operations are gone
        ("operation=crag_grade", "operation"),
        ("environment=staging", "environment"),
        ("client_tag=Not%20Valid", "client_tag"),
        ("project_id=bad%20id", "project_id"),
    ],
    ids=["start-after-end", "span-over-366-days", "not-a-date", "answer", "crag-grade", "environment", "client-tag", "project-id"],
)
def test_invalid_queries_are_400(client, query, field):
    response = client.get(f"{URL}?{query}", headers=INGEST_HEADERS)
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["details"][0]["field"]) == ("validation_error", field)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "x" * 40}], ids=["missing-key", "wrong-key"])
def test_a_missing_or_wrong_key_is_401(client, headers):
    response = client.get(URL, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


# --- the per-ingest usage block ---


def test_the_usage_block_sums_one_ingests_ledger_rows():
    records = [
        ledger_row("2026-11-01", "embedding", EMBEDDING, "dev", None, cost=0.00013, input_tokens=1_000, total_tokens=1_000),
        ledger_row("2026-11-01", "embedding", EMBEDDING, "dev", None, cost=0.00026, input_tokens=2_000, total_tokens=2_000),
        ledger_row("2026-11-01", "vision_summary", TERRA, "dev", None, status="error", cost=0.0),
    ]
    embedding = ZERO | {"calls": 2, "input_tokens": 3_000, "total_tokens": 3_000, "estimated_cost_usd": 0.00039}
    vision = ZERO | {"calls": 1, "errors": 1}
    assert usage_block(records) == ZERO | {
        "calls": 3,
        "errors": 1,
        "input_tokens": 3_000,
        "total_tokens": 3_000,
        "estimated_cost_usd": 0.00039,
        "by_operation": {"embedding": embedding, "vision_summary": vision},
    }
