"""Opt-in live ingest (PLAN.md Slice 3, a few cents): a generated 3-page PDF with a table, a raster
figure and a vector figure goes through the real app, OpenAI and Atlas into a throwaway project,
is checked collection by collection, then deleted.

Run (PowerShell): $env:RUN_LIVE = "1"; .venv\\Scripts\\python -m pytest -m live tests/live/test_live_ingest.py
Ledger rows and figure_summaries are kept on purpose: audit records and a shared cache.
"""

import os
import time
import uuid

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE") != "1", reason="live OpenAI and Atlas calls need RUN_LIVE=1"),
]


def three_page_pdf(seed: int) -> bytes:
    """Fresh pixels on every run (seeded noise, random bar heights), so the shared figure cache
    misses and the vision path really runs."""
    rng = np.random.default_rng(seed)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Live ingest test: quarterly revenue", fontsize=16)
        page.insert_text((72, 110), "Table 1: Revenue by region (EUR m)", fontsize=11)
        for r, row in enumerate([["Region", "Q1", "Q2"], ["EU", "1.2", "1.4"], ["US", "2.0", "2.3"]]):
            for c, cell in enumerate(row):
                rect = pymupdf.Rect(72 + 120 * c, 120 + 20 * r, 192 + 120 * c, 140 + 20 * r)
                page.draw_rect(rect, color=(0, 0, 0), width=0.5)
                page.insert_text((rect.x0 + 6, rect.y0 + 14), cell, fontsize=10)

        page = document.new_page()
        side = 240
        checker = np.indices((side, side)).sum(axis=0) // 24 % 2 * 200
        pixels = (checker + rng.integers(0, 50, (side, side))).astype(np.uint8)
        page.insert_text((72, 72), "Figure 1 shows a noisy checkerboard test pattern.", fontsize=11)
        page.insert_image(pymupdf.Rect(72, 90, 312, 330), pixmap=pymupdf.Pixmap(pymupdf.csGRAY, side, side, pixels.tobytes(), 0))
        page.insert_text((72, 350), "Figure 1: Checkerboard", fontsize=10)

        page = document.new_page()
        page.insert_text((72, 72), "Figure 2 compares revenue across four quarters.", fontsize=11)
        shape = page.new_shape()
        for quarter in range(4):
            height, x = int(rng.integers(30, 150)), 100 + 50 * quarter
            shape.draw_rect(pymupdf.Rect(x, 300 - height, x + 30, 300))
            shape.finish(fill=(0.2, 0.4, 0.8), color=None)
            page.insert_text((x + 8, 315), f"Q{quarter + 1}", fontsize=9)
        shape.commit()
        page.insert_text((72, 340), "Figure 2: Revenue by quarter", fontsize=10)
        return document.tobytes()


def test_live_ingest_writes_every_collection_then_deletes(tmp_path):
    settings = Settings(app_env="test", upload_dir=tmp_path / "uploads")  # the real .env, as test traffic
    project_id, source_id = f"livetest-{uuid.uuid4().hex[:8]}", f"live-{uuid.uuid4().hex[:8]}"
    headers = {"X-API-Key": settings.ingest_api_keys[0], "X-Client-Tag": "pytest-live"}
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/documents/ingest",
            headers=headers,
            data={"project_id": project_id, "source_id": source_id},
            files={"file": ("live.pdf", three_page_pdf(uuid.uuid4().int % 2**32))},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        try:
            deadline = time.monotonic() + 300
            while (job := client.get(f"/api/v1/jobs/{job_id}", headers=headers).json())["status"] in ("queued", "running"):
                assert time.monotonic() < deadline, job
                time.sleep(2)
            assert job["status"] == "succeeded", job
            assert job["counts"]["figures"]["summarized"] >= 2

            store = client.app.state.store
            parents = list(store.parents.find({"source_id": source_id}))
            assert {parent["ingest_id"] for parent in parents} == {job_id}
            assert {parent["content_type"] for parent in parents} == {"text", "table", "figure"}
            assert store.chunks.count_documents({"source_id": source_id, "ingest_id": job_id}) == job["counts"]["chunks"]
            keys = [parent["summary_key"] for parent in parents if parent["content_type"] == "figure"]
            assert store.summaries.count_documents({"_id": {"$in": keys}}) == len(keys)
            rows = list(store.usage.find({"job_id": job_id}))
            assert {"embedding", "vision_summary"} <= {row["operation"] for row in rows}
            assert all(row["status"] == "success" and row["project_id"] == project_id for row in rows)
        finally:
            assert client.delete(f"/api/v1/documents/{source_id}", headers=headers).status_code == 200
