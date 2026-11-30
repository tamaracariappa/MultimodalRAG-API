"""Opt-in live smoke (a fraction of a cent): one embedding of "ping" through AIClient, written to
the real api_usage ledger as APP_ENV=test traffic.

Run (PowerShell): $env:RUN_LIVE = "1"; .venv\\Scripts\\python -m pytest -m live tests/live/test_live_openai.py
Ledger rows are kept on purpose: they are audit records.
"""

import os
import uuid

import certifi
import pytest
from pymongo import MongoClient

from app.config import Settings
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.storage.mongo_store import MongoStore

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="live OpenAI and Atlas calls need RUN_LIVE=1"),
]


def test_live_embedding_writes_a_complete_ledger_row():
    settings = Settings(app_env="test")  # the real .env, stamped as test traffic
    client = MongoClient(settings.mongodb_uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=5000, tz_aware=True)
    try:
        store = MongoStore(client[settings.mongodb_db])
        ai = AIClient(settings, store)
        ctx = UsageContext(project_id=f"livetest-{uuid.uuid4().hex[:8]}", request_id=uuid.uuid4().hex, client_tag="pytest-live")

        [vector] = ai.embed(["ping"], ctx=ctx)

        assert len(vector) == settings.embedding_dimensions
        [row] = store.usage.find({"request_id": ctx.request_id})
        assert (row["operation"], row["status"], row["environment"], row["client_tag"]) == (
            "embedding",
            "success",
            "test",
            "pytest-live",
        )
        assert row["input_tokens"] > 0 and row["estimated_cost_usd"] > 0 and row["openai_request_id"]
    finally:
        client.close()
