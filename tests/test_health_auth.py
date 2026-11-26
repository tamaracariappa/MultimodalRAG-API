"""Health, scoped API keys, request ids and the uniform error envelope (PLAN.md §4.1, §4.2)."""

import re
import socket

import certifi
import mongomock
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

from app import main
from app.api.deps import require_any_key
from app.errors import AppError
from app.storage.mongo_store import MongoStore
from factories import INGEST_HEADERS, INGEST_KEY, QUERY_HEADERS, QUERY_KEY, make_settings

JOB_URL = "/api/v1/jobs/" + "0" * 32
VECTOR_FIELDS = [
    {"type": "vector", "path": "embedding", "numDimensions": 1536, "similarity": "cosine"},
    {"type": "filter", "path": "source_id"},
    {"type": "filter", "path": "content_type"},
    {"type": "filter", "path": "project_id"},
]


def _raise_no_servers(*_args, **_kwargs):
    raise ServerSelectionTimeoutError("no servers available")


# --- health ---


def test_health_is_open_and_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mongo": "ok",
        "vector_index": "unknown",  # mongomock cannot list Atlas Search indexes
        "environment": "test",
        "version": "0.1.0",
    }


def test_health_degrades_when_ping_fails(client, monkeypatch):
    monkeypatch.setattr(client.app.state.store, "ping", _raise_no_servers)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert (response.json()["status"], response.json()["mongo"]) == ("degraded", "error")


@pytest.mark.parametrize("state", ["missing", "mismatch", "BUILDING"])
def test_health_degrades_when_vector_index_is_unusable(client, state):
    client.app.state.vector_index = state
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["vector_index"] == state


class FakeChunks:
    def __init__(self, indexes):
        self.indexes = indexes

    def list_search_indexes(self, name):
        return iter(self.indexes)


@pytest.mark.parametrize(
    ("indexes", "expected"),
    [
        ([{"status": "READY", "latestDefinition": {"fields": VECTOR_FIELDS}}], "READY"),
        ([{"status": "BUILDING", "latestDefinition": {"fields": VECTOR_FIELDS}}], "BUILDING"),
        ([], "missing"),
        (
            [{"status": "READY", "latestDefinition": {"fields": [{**VECTOR_FIELDS[0], "numDimensions": 3072}, *VECTOR_FIELDS[1:]]}}],
            "mismatch",
        ),
        ([{"status": "READY", "latestDefinition": {"fields": VECTOR_FIELDS[:2]}}], "mismatch"),
    ],
    ids=["ready", "building", "missing", "wrong-dimensions", "missing-filters"],
)
def test_vector_index_state(indexes, expected):
    store = MongoStore(mongomock.MongoClient()["db"])
    store.chunks = FakeChunks(indexes)
    assert store.vector_index_state("vector_index", 1536) == expected


def test_startup_fails_fast_when_mongo_is_down(upload_dir, mongo, monkeypatch):
    monkeypatch.setattr(MongoStore, "ping", _raise_no_servers)
    app = main.create_app(make_settings(upload_dir), mongo_client=mongo)
    with pytest.raises(ServerSelectionTimeoutError), TestClient(app):
        pass


def test_lifespan_builds_a_tls_client_and_closes_it(upload_dir, monkeypatch):
    seen = {}

    class RecordingClient(mongomock.MongoClient):
        def __init__(self, uri, **options):
            seen.update(uri=uri, options=options)
            super().__init__(tz_aware=True)

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(main, "MongoClient", RecordingClient)
    with TestClient(main.create_app(make_settings(upload_dir))) as client:
        assert client.get("/health").status_code == 200
    assert seen["options"] == {
        "tlsCAFile": certifi.where(),
        "serverSelectionTimeoutMS": 5000,
        "appname": "multimodal-rag-api",
        "tz_aware": True,
    }
    assert seen["closed"] is True


# --- scoped API keys ---


def test_missing_and_wrong_keys_get_the_same_401(client):
    trace = {"X-Request-ID": "same-trace"}
    missing = client.get(JOB_URL, headers=trace)
    wrong = client.get(JOB_URL, headers={**trace, "X-API-Key": "w" * 40})
    assert missing.status_code == wrong.status_code == 401
    assert missing.json() == wrong.json()
    assert missing.json()["error"]["code"] == "unauthorized"


def test_query_key_on_an_ingest_route_is_403(client):
    response = client.get(JOB_URL, headers=QUERY_HEADERS)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "insufficient_scope"


def test_every_listed_ingest_key_is_accepted(make_client):
    old_key, new_key = "old-ingest-key".ljust(40, "0"), "new-ingest-key".ljust(40, "1")
    client = make_client(ingest_api_keys=f"{old_key}, {new_key}")
    for key in (old_key, new_key):
        response = client.get(JOB_URL, headers={"X-API-Key": key})
        assert response.status_code == 404  # authenticated; the job simply does not exist
        assert response.json()["error"]["code"] == "job_not_found"


@pytest.mark.parametrize(
    "overrides",
    [
        {"query_api_keys": INGEST_KEY},
        {"query_api_keys": f"{QUERY_KEY},{INGEST_KEY}"},
        {"ingest_api_keys": "short-key"},
        {"ingest_api_keys": " , "},
    ],
    ids=["same-key-both-scopes", "overlap-inside-list", "too-short", "no-keys"],
)
def test_bad_key_configuration_is_rejected_without_echoing_keys(upload_dir, overrides):
    with pytest.raises(ValidationError) as excinfo:
        make_settings(upload_dir, **overrides)
    message = str(excinfo.value)
    assert INGEST_KEY not in message
    assert "short-key" not in message


def test_shared_read_routes_accept_either_scope(upload_dir):
    check = require_any_key()
    settings = make_settings(upload_dir)
    assert check(settings, INGEST_KEY) == "ingest"
    assert check(settings, QUERY_KEY) == "query"
    with pytest.raises(AppError) as excinfo:
        check(settings, None)
    assert (excinfo.value.status_code, excinfo.value.code) == (401, "unauthorized")


# --- request id and error envelope ---


def test_well_formed_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "mern:abc-123.4"})
    assert response.headers["X-Request-ID"] == "mern:abc-123.4"


@pytest.mark.parametrize("incoming", [None, "has space", "x" * 65])
def test_request_id_is_generated_otherwise(client, incoming):
    response = client.get(JOB_URL, headers={"X-Request-ID": incoming} if incoming else {})
    request_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert response.json()["error"]["request_id"] == request_id


def test_unknown_route_uses_the_envelope(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert response.headers["X-Request-ID"]


def test_unexpected_error_hides_internals(make_client, monkeypatch):
    client = make_client(raise_server_exceptions=False)

    def broken(job_id):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(client.app.state.store, "get_job", broken)
    response = client.get(JOB_URL, headers={**INGEST_HEADERS, "X-Request-ID": "trace-500"})
    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
            "request_id": "trace-500",
            "details": None,
        }
    }
    assert response.headers["X-Request-ID"] == "trace-500"


def test_database_outage_is_503_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(client.app.state.store, "get_job", _raise_no_servers)
    response = client.get(JOB_URL, headers=INGEST_HEADERS)
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert response.json()["error"]["code"] == "database_unavailable"


@pytest.mark.parametrize(("enable_docs", "status"), [(True, 200), (False, 404)])
def test_docs_can_be_switched_off(make_client, enable_docs, status):
    client = make_client(enable_docs=enable_docs)
    assert client.get("/docs").status_code == status
    assert client.get("/openapi.json").status_code == status


def test_offline_guard_blocks_external_connections():
    with pytest.raises(RuntimeError, match="Offline tests"):
        socket.create_connection(("example.com", 443), timeout=1)
