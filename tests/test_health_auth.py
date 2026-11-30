"""Health, the ingest API key, request ids and the uniform error envelope."""

import re
import socket

import certifi
import mongomock
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

from app import main
from app.api.deps import require_ingest_key
from app.errors import AppError
from app.storage.mongo_store import MongoStore
from factories import DOC_ID, INGEST_HEADERS, INGEST_KEY, make_settings

DOC_URL = f"/api/v1/documents/{DOC_ID}"


def _raise_no_servers(*_args, **_kwargs):
    raise ServerSelectionTimeoutError("no servers available")


# --- health ---


def test_health_is_open_and_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mongo": "ok", "environment": "test", "version": "0.1.0"}


def test_health_is_500_when_the_ping_fails(client, monkeypatch):
    monkeypatch.setattr(client.app.state.store, "ping", _raise_no_servers)
    response = client.get("/health", headers={"X-Request-ID": "probe-1"})
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "database_unavailable",
        "message": "The database is unavailable.",
        "request_id": "probe-1",
        "details": None,
    }


def test_startup_fails_fast_when_mongo_is_down(upload_dir, mongo, monkeypatch):
    monkeypatch.setattr(MongoStore, "ping", _raise_no_servers)
    app = main.create_app(make_settings(upload_dir), mongo_client=mongo)
    with pytest.raises(ServerSelectionTimeoutError), TestClient(app):
        pass


def test_lifespan_builds_a_tls_client_creates_ledger_indexes_and_closes_it(upload_dir, monkeypatch):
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
        indexes = client.app.state.store.usage.index_information()
    assert seen["options"] == {
        "tlsCAFile": certifi.where(),
        "serverSelectionTimeoutMS": 5000,
        "appname": "multimodal-rag-api",
        "tz_aware": True,
    }
    assert {"day", "project_day"} <= set(indexes)
    assert seen["closed"] is True


# --- the ingest API key ---


def test_missing_and_wrong_keys_get_the_same_401(client):
    trace = {"X-Request-ID": "same-trace"}
    missing = client.get(DOC_URL, headers=trace)
    wrong = client.get(DOC_URL, headers={**trace, "X-API-Key": "w" * 40})
    assert missing.status_code == wrong.status_code == 401
    assert missing.json() == wrong.json()
    assert missing.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_every_document_route_needs_a_key(client, method):
    assert client.request(method, DOC_URL).status_code == 401


def test_every_listed_ingest_key_is_accepted(make_client):
    old_key, new_key = "old-ingest-key".ljust(40, "0"), "new-ingest-key".ljust(40, "1")
    client = make_client(ingest_api_keys=f"{old_key}, {new_key}")
    for key in (old_key, new_key):
        response = client.get(DOC_URL, headers={"X-API-Key": key})
        assert response.status_code == 404  # authenticated; the document simply does not exist
        assert response.json()["error"]["code"] == "document_not_found"


@pytest.mark.parametrize("keys", ["short-key", " , "], ids=["too-short", "no-keys"])
def test_bad_key_configuration_is_rejected_without_echoing_keys(upload_dir, keys):
    with pytest.raises(ValidationError) as excinfo:
        make_settings(upload_dir, ingest_api_keys=keys)
    assert "short-key" not in str(excinfo.value)


def test_require_ingest_key_compares_every_key(upload_dir):
    settings = make_settings(upload_dir)
    assert require_ingest_key(settings, INGEST_KEY) is None
    for key in (None, "", INGEST_KEY[:-1]):
        with pytest.raises(AppError) as excinfo:
            require_ingest_key(settings, key)
        assert (excinfo.value.status_code, excinfo.value.code) == (401, "unauthorized")


def test_an_old_env_with_query_keys_still_starts(upload_dir):
    assert make_settings(upload_dir, query_api_keys="query-test-key-0123456789abcdef01234").ingest_api_keys == (INGEST_KEY,)


# --- request id and error envelope ---


def test_well_formed_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "mern:abc-123.4"})
    assert response.headers["X-Request-ID"] == "mern:abc-123.4"


@pytest.mark.parametrize("incoming", [None, "has space", "x" * 65])
def test_request_id_is_generated_otherwise(client, incoming):
    response = client.get(DOC_URL, headers={"X-Request-ID": incoming} if incoming else {})
    request_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert response.json()["error"]["request_id"] == request_id


def test_unknown_route_uses_the_envelope(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert response.headers["X-Request-ID"]


def test_a_database_outage_is_500(client, monkeypatch):
    monkeypatch.setattr(mongomock.Collection, "find_one", _raise_no_servers)
    response = client.get(DOC_URL, headers=INGEST_HEADERS)
    assert (response.status_code, response.json()["error"]["code"]) == (500, "database_unavailable")
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize(("enable_docs", "status"), [(True, 200), (False, 404)])
def test_docs_can_be_switched_off(make_client, enable_docs, status):
    client = make_client(enable_docs=enable_docs)
    assert client.get("/docs").status_code == status
    assert client.get("/openapi.json").status_code == status


def test_the_openapi_contract_lists_the_extraction_routes_only(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {
        "/health",
        "/api/v1/documents/ingest",
        "/api/v1/documents/ingest-url",
        "/api/v1/documents/{document_id}",
        "/api/v1/usage/summary",
    }
    assert set(paths["/api/v1/documents/ingest"]["post"]["responses"]) == {"201", "400", "401", "404", "409", "500"}
    assert all("422" not in operation["responses"] for path in paths.values() for operation in path.values())


def test_offline_guard_blocks_external_connections():
    with pytest.raises(RuntimeError, match="Offline tests"):
        socket.create_connection(("example.com", 443), timeout=1)
