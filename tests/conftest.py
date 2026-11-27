"""Offline guard (PLAN.md §6.0): settings never read .env, sockets cannot leave the machine,
MongoDB is mongomock in-process, OpenAI is FakeOpenAI and ingest jobs run inline."""

import contextlib
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import mongomock
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from factories import TEST_DB, make_settings
from fake_openai import FakeOpenAI

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _require_local(host: object) -> None:
    if host not in LOCAL_HOSTS:
        raise RuntimeError(f"Offline tests may not open network connections (to {host!r}).")


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live"):
        return  # opt-in live tests (RUN_LIVE=1) call OpenAI and Atlas on purpose
    real_connect = socket.socket.connect
    real_create_connection = socket.create_connection

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            _require_local(address[0])
        return real_connect(sock, address)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        _require_local(address[0])
        return real_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


@pytest.fixture
def upload_dir(tmp_path: Path) -> Path:
    return tmp_path / "uploads"


@pytest.fixture
def mongo() -> mongomock.MongoClient:
    return mongomock.MongoClient(tz_aware=True)


@pytest.fixture
def db(mongo: mongomock.MongoClient) -> mongomock.Database:
    return mongo[TEST_DB]


@pytest.fixture
def fake_openai() -> FakeOpenAI:
    return FakeOpenAI()


class InlineExecutor:
    """Runs each submitted job at once, in the calling thread: deterministic ingest tests."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> None:
        fn(*args, **kwargs)


@pytest.fixture
def executor() -> Any:
    """Intake-only modules override this with a mock executor, so their jobs stay queued."""
    return InlineExecutor()


@pytest.fixture
def make_client(
    upload_dir: Path, mongo: mongomock.MongoClient, fake_openai: FakeOpenAI, executor: Any
) -> Iterator[Callable[..., TestClient]]:
    """Build TestClients with setting overrides (and optionally `executor=`); each runs the real
    lifespan, startup recovery included, against the shared mongomock."""
    with contextlib.ExitStack() as stack:

        def build(*, raise_server_exceptions: bool = True, **overrides: Any) -> TestClient:
            jobs_executor = overrides.pop("executor", executor)
            settings = make_settings(upload_dir, **overrides)
            app = create_app(settings, mongo_client=mongo, openai_client=fake_openai, executor=jobs_executor)
            return stack.enter_context(TestClient(app, raise_server_exceptions=raise_server_exceptions))

        yield build


@pytest.fixture
def client(make_client: Callable[..., TestClient]) -> TestClient:
    return make_client()
