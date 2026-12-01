"""Opt-in live smoke (a fraction of a cent): one embedding of "ping" through AIClient, with the
buffered ledger row checked in memory. Nothing is written to MongoDB.

Run (PowerShell): $env:RUN_LIVE = "1"; .venv\\Scripts\\python -m pytest -m live tests/live/test_live_openai.py
"""

import os
import uuid

import pytest

from app.config import Settings
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="live OpenAI calls need RUN_LIVE=1"),
]


def test_live_embedding_records_a_complete_ledger_row():
    settings = Settings(app_env="test")  # the real .env, stamped as test traffic
    ctx = UsageContext(tenant_id=f"livetest-{uuid.uuid4().hex[:8]}", document_id="live", client_tag="pytest-live")

    [vector] = AIClient(settings).embed(["ping"], ctx=ctx)

    assert len(vector) == settings.embedding_dimensions
    [row] = ctx.records
    assert (row["operation"], row["status"], row["environment"], row["client_tag"]) == ("embedding", "success", "test", "pytest-live")
    assert row["input_tokens"] > 0 and row["estimated_cost_usd"] > 0 and row["openai_request_id"]
