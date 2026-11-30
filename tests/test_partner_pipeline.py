"""Partner plugin (app/rag/partner_pipeline.py): flat chunking, embedding rows, Extended JSON and
the export CLI. The ingest_document path itself is covered by tests/test_documents_api.py and
tests/test_worker.py. Offline: FakeOpenAI, mongomock and httpx.MockTransport."""

import json
import re
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest
from bson import ObjectId, json_util

from app.extractors.base import ExtractedTable, ExtractedText, FigureCandidate
from app.rag import partner_pipeline as pp
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.storage.mongo_store import MongoStore
from app.storage.partner_store import PartnerTenantStore
from factories import TEST_DB, hybrid_pdf_bytes, make_settings, report_pdf_bytes
from fake_openai import FakeOpenAI, embed_inputs, embedding_response, text_response
from scripts import export_partner_json as cli

DOC_ID = "6650f0c2e4b0a1b2c3d4e5f6"
ROW_KEYS = ["_id", "documentId", "chunkNumber", "chunkData", "chunkEmbedding", "__v", "createdAt", "updatedAt"]
DATE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
NO_OCR = {"detected": 0, "transcribed": 0, "cached": 0, "skipped_cap": 0, "failed": 0}


@pytest.fixture
def settings(tmp_path):
    return make_settings(
        tmp_path / "uploads", usage_fallback_path=tmp_path / "logs" / "usage.jsonl", s3_allowed_hosts="s3.amazonaws.com"
    )


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(report_pdf_bytes())
    return path


def figure(unit, locator, caption, area=1.0):
    return FigureCandidate(unit, {"kind": "pdf_raster"}, locator, f"hash-{unit}-{caption}", caption, area)


# --- flat chunking ---


def test_prose_windows_hold_2000_chars_with_a_header_and_overlap():
    text = " ".join(f"Sentence {n} reports revenue for region {n}." for n in range(1, 151))
    chunks = pp.flat_chunks("report.pdf", [ExtractedText(3, text, {"page": 3})], [], [], [])
    assert len(chunks) >= 3
    bodies = []
    for number, chunk in enumerate(chunks):
        assert (chunk.chunk_number, chunk.content_type, chunk.page, chunk.locator) == (number, "text", 3, {"page": 3})
        assert chunk.chunk_data.startswith("report.pdf | page 3\n")
        assert len(chunk.chunk_data) <= pp.PARTNER_PROSE_CHARS
        bodies.append(chunk.chunk_data.removeprefix("report.pdf | page 3\n"))
    for previous, current in zip(bodies, bodies[1:]):
        shared = max(k for k in range(len(current) + 1) if previous.endswith(current[:k]))
        assert 0 < shared <= pp.PARTNER_PROSE_OVERLAP  # whole sentences repeated, never more
    assert all(any(f"Sentence {n} " in body for body in bodies) for n in range(1, 151))


def test_tables_split_on_whole_rows_and_repeat_their_header():
    rows = [[f"Region {n}", f"{n}.0", f"{n * 2}.5"] for n in range(300)]
    table = ExtractedTable(2, ["Region", "Q1", "Q2"], rows, "Table 4: Revenue\n by region", {"page": 2, "table": 1})
    chunks = pp.flat_chunks("report.pdf", [], [table], [], [])
    head = "Table (page 2): Table 4: Revenue by region\n| Region | Q1 | Q2 |\n|---|---|---|\n"
    assert len(chunks) > 1
    seen = []
    for chunk in chunks:
        assert (chunk.content_type, chunk.page) == ("table", 2)
        assert chunk.chunk_data.startswith(head)
        assert len(chunk.chunk_data) <= pp.PARTNER_TABLE_CHARS
        seen += chunk.chunk_data.removeprefix(head).split("\n")
    assert seen == [f"| Region {n} | {n}.0 | {n * 2}.5 |" for n in range(300)]
    bare = pp.flat_chunks("r.pdf", [], [ExtractedTable(1, ["A"], [], "", {"page": 1, "table": 1})], [], [])
    assert [chunk.chunk_data for chunk in bare] == ["Table (page 1):\n| A |\n|---|"]


def test_figures_are_inline_with_their_summary_or_their_caption_alone():
    figures = [figure(2, {"page": 2}, "Figure 1: Checker pattern"), figure(1, {"image": True}, "\x00")]
    described = [("k1", "A gray checkerboard.", "summarized"), ("k2", "", "pending")]
    chunks = pp.flat_chunks("report.pdf", [], [], figures, described)
    assert [(chunk.chunk_data, chunk.content_type) for chunk in chunks] == [
        ("Figure (image): Caption: figure on image of report.pdf", "figure"),
        ("Figure (page 2): A gray checkerboard.\nCaption: Figure 1: Checker pattern", "figure"),
    ]


def test_chunks_follow_the_page_then_text_table_figure():
    texts = [ExtractedText(2, "Page two prose.", {"page": 2}), ExtractedText(1, "Page one prose.", {"page": 1})]
    tables = [ExtractedTable(1, ["A"], [["1"]], "", {"page": 1, "table": 1})]
    chunks = pp.flat_chunks("r.pdf", texts, tables, [figure(1, {"page": 1}, "Figure 1")], [("k", "", "failed")])
    assert [(chunk.chunk_number, chunk.page, chunk.content_type) for chunk in chunks] == [
        (0, 1, "text"),
        (1, 1, "table"),
        (2, 1, "figure"),
        (3, 2, "text"),
    ]


# --- extract_partner_chunks ---


def test_extraction_summarises_figures_and_reuses_the_tenant_cache(report, settings, mongo):
    store = PartnerTenantStore(mongo, "acme", db_name=TEST_DB)
    ledger = MongoStore(mongo[TEST_DB])
    fake = FakeOpenAI(text_response("A gray checkerboard."), text_response("Four blue bars."))
    run = {"settings": settings, "ctx": UsageContext(), "cache_store": store}

    result = pp.extract_partner_chunks(report, "report.pdf", "pdf", ai=AIClient(settings, ledger, fake), **run)

    assert result.counts == {
        "units": 2,
        "chunks": 5,
        "by_type": {"text": 2, "table": 1, "figure": 2},
        "figures": {"candidates": 3, "skipped": 1, "summarized": 2, "cached": 0, "pending": 0, "failed": 0},
        "ocr": NO_OCR,
    }
    assert (result.skips["by_reason"], result.warnings) == ({"inside_table_or_image": 1}, [])
    assert [chunk.content_type for chunk in result.chunks] == ["text", "table", "text", "figure", "figure"]
    assert [chunk.chunk_number for chunk in result.chunks] == [0, 1, 2, 3, 4]
    assert {chunk.chunk_data.split("\n")[0] for chunk in result.chunks[3:]} == {
        "Figure (page 2): A gray checkerboard.",
        "Figure (page 2): Four blue bars.",
    }

    again = pp.extract_partner_chunks(report, "report.pdf", "pdf", ai=AIClient(settings, ledger, FakeOpenAI()), **run)
    assert again.counts["figures"]["cached"] == 2  # no vision call the second time
    assert [chunk.chunk_data for chunk in again.chunks] == [chunk.chunk_data for chunk in result.chunks]


def test_without_a_cache_or_vision_budget_figures_keep_their_captions(report, settings, db):
    fake = FakeOpenAI()
    ai = AIClient(settings, MongoStore(db), fake)
    result = pp.extract_partner_chunks(
        report, "report.pdf", "pdf", settings=settings, ai=ai, ctx=UsageContext(), max_vision_calls=0
    )
    assert result.counts["figures"]["pending"] == 2
    assert all(chunk.chunk_data.startswith("Figure (page 2): Caption: ") for chunk in result.chunks[3:])
    assert fake.calls == []


@pytest.mark.parametrize(("max_ocr_pages", "outcome"), [(None, "transcribed"), (0, "skipped_cap")])
def test_scanned_pages_become_text_chunks(tmp_path, settings, db, max_ocr_pages, outcome):
    path = tmp_path / "scan.pdf"
    path.write_bytes(hybrid_pdf_bytes())
    fake = FakeOpenAI(text_response("Scanned words."))
    ai = AIClient(settings, MongoStore(db), fake)
    result = pp.extract_partner_chunks(
        path, "scan.pdf", "pdf", settings=settings, ai=ai, ctx=UsageContext(), max_ocr_pages=max_ocr_pages
    )
    assert result.counts["ocr"] == {**NO_OCR, "detected": 1, outcome: 1}
    scanned = [chunk for chunk in result.chunks if chunk.locator.get("ocr")]
    if outcome == "transcribed":
        assert [(chunk.chunk_data, chunk.page, chunk.content_type) for chunk in scanned] == [
            ("scan.pdf | page 2\nScanned words.", 2, "text")
        ]
    else:
        assert (scanned, len(fake.calls)) == ([], 0)
        assert result.warnings == ["1 scanned page(s) were not transcribed: the OCR cap is 0 pages per ingest."]


# --- embedding rows ---


def test_rows_have_the_partner_shape_and_bill_the_small_model(settings, db):
    fake = FakeOpenAI(embedding_response(128, prompt_tokens=1_000), embedding_response(2, prompt_tokens=50))
    ai = AIClient(settings, MongoStore(db), fake)
    chunks = [pp.PartnerChunk(n, f"chunk {n}", "text", 1, {"page": 1}) for n in range(130)]

    docs = pp.embed_partner_chunks(chunks, document_id=DOC_ID, ai=ai, ctx=UsageContext())

    assert [len(kwargs["input"]) for _, kwargs in fake.calls] == [128, 2]
    assert {(kwargs["model"], kwargs["dimensions"]) for _, kwargs in fake.calls} == {("text-embedding-3-small", 1536)}
    first = docs[0]
    assert list(first) == ROW_KEYS
    assert isinstance(first["_id"], ObjectId) and len({doc["_id"] for doc in docs}) == 130
    assert (first["documentId"], first["chunkNumber"], first["chunkData"], first["__v"]) == (DOC_ID, 0, "chunk 0", 0)
    assert [doc["chunkNumber"] for doc in docs] == list(range(130))
    assert all(len(doc["chunkEmbedding"]) == 1536 for doc in docs)
    assert all(isinstance(value, float) for value in first["chunkEmbedding"])
    assert first["createdAt"] == first["updatedAt"]
    assert first["createdAt"].tzinfo is UTC and first["createdAt"].microsecond % 1000 == 0
    # $0.02 per 1M input tokens: 1,000 and 50 tokens
    assert sorted(row["estimated_cost_usd"] for row in db.api_usage.find()) == [0.000001, 0.00002]
    assert pp.embed_partner_chunks([], document_id=DOC_ID, ai=ai, ctx=UsageContext()) == []


@pytest.mark.parametrize("include_meta", [False, True])
def test_include_meta_adds_content_type_page_and_locator(include_meta):
    chunk = pp.PartnerChunk(0, "x", "table", 4, {"page": 4, "table": 1})
    [doc] = pp.partner_docs([chunk], [[0.5]], document_id=ObjectId(DOC_ID), include_meta=include_meta)
    assert doc["documentId"] == DOC_ID  # always a string, even when given an ObjectId
    meta = {"content_type": "table", "page": 4, "locator": {"page": 4, "table": 1}}
    assert {name: doc[name] for name in meta if name in doc} == (meta if include_meta else {})
    assert list(doc)[: len(ROW_KEYS)] == ROW_KEYS


# --- Extended JSON ---


def test_extended_json_matches_compass_exports_and_round_trips():
    chunks = [pp.PartnerChunk(n, f"Ünïcode chunk {n}", "text", 1, {"page": 1}) for n in range(2)]
    docs = pp.partner_docs(chunks, [[0.1] * 1536, [-0.25] * 1536], document_id=DOC_ID)

    exported = pp.to_partner_extended_json(docs)

    rows = json.loads(exported)
    assert len(rows) == 2
    row = rows[1]
    assert list(row) == ROW_KEYS
    assert row["_id"] == {"$oid": str(docs[1]["_id"])} and re.fullmatch(r"[0-9a-f]{24}", row["_id"]["$oid"])
    assert (row["documentId"], row["chunkNumber"], row["chunkData"], row["__v"]) == (DOC_ID, 1, "Ünïcode chunk 1", 0)
    assert len(row["chunkEmbedding"]) == 1536 and all(isinstance(value, float) for value in row["chunkEmbedding"])
    assert DATE.fullmatch(row["createdAt"]["$date"]) and DATE.fullmatch(row["updatedAt"]["$date"])
    assert "Ünïcode" in exported  # UTF-8, as Compass writes it
    assert json_util.loads(exported, json_options=json_util.JSONOptions(tz_aware=True)) == docs  # mongoimport-exact


def test_dates_always_carry_milliseconds_in_utc():
    india = timezone(timedelta(hours=5, minutes=30))
    whole = datetime(2026, 11, 30, 17, 0, tzinfo=india)
    exported = pp.to_partner_extended_json([{"createdAt": whole, "updatedAt": whole.replace(microsecond=123999)}])
    assert json.loads(exported) == [
        {"createdAt": {"$date": "2026-11-30T11:30:00.000Z"}, "updatedAt": {"$date": "2026-11-30T11:30:00.123Z"}}
    ]
    with pytest.raises(TypeError, match="set is not JSON serializable"):
        pp.to_partner_extended_json([{"tags": {"a"}}])


# --- the export CLI ---


def export(*argv, **seams):
    return cli.main([str(arg) for arg in argv], **seams)


def test_cli_exports_offline_and_logs_usage_to_the_jsonl_fallback(tmp_path, report, settings, capsys):
    out = tmp_path / "exports" / "report.json"
    fake = FakeOpenAI(text_response("A gray checkerboard."), text_response("Four blue bars."), embed_inputs)

    code = export(report, "--document-id", DOC_ID, "--out", out, "--max-vision-calls", "30", settings=settings, openai_client=fake)

    assert code == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [row["chunkNumber"] for row in rows] == [0, 1, 2, 3, 4]
    assert {row["documentId"] for row in rows} == {DOC_ID}
    assert all(len(row["chunkEmbedding"]) == 1536 for row in rows) and "content_type" not in rows[0]
    printed = capsys.readouterr().out
    for line in (
        "Chunks: 5 (text 2, table 1, figure 2)",
        "OCR pages: detected 0, transcribed 0, cached 0, skipped_cap 0, failed 0",
        "Figures: candidates 3, skipped 1, summarized 2, cached 0, pending 0, failed 0",
        "Figure skips: inside_table_or_image 1",
        "OpenAI: 3 calls (embedding 1, vision_summary 2), 18,110 tokens, $0.029197",
        f"Wrote 5 rows to {out}",
    ):
        assert line in printed.splitlines()
    ledger = [json_util.loads(line) for line in settings.usage_fallback_path.read_text(encoding="utf-8").splitlines()]
    assert sorted(row["operation"] for row in ledger) == ["embedding", "vision_summary", "vision_summary"]
    assert list((settings.upload_dir / ".tmp").iterdir()) == []  # the validated copy is gone


def test_cli_with_atlas_fetches_a_url_and_writes_only_inside_the_configured_db(tmp_path, settings, mongo, capsys):
    content = report_pdf_bytes()

    def s3(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"Content-Length": str(len(content))})
        return httpx.Response(200, content=content)

    out = tmp_path / "exports" / "url.json"
    fake = FakeOpenAI(text_response("One."), text_response("Two."), embed_inputs)
    code = export(
        "https://bucket.s3.amazonaws.com/reports/Q3%20report.pdf",
        "--document-id", "doc-7", "--out", out, "--tenant-id", "acme",
        "--use-atlas", "--write-db", "--include-meta",
        settings=settings, openai_client=fake, mongo_client=mongo, http_client=httpx.Client(transport=httpx.MockTransport(s3)),
    )  # fmt: skip

    assert code == 0
    assert mongo.list_database_names() == [TEST_DB]  # MONGODB_DB only: no tenant database
    db = mongo[TEST_DB]
    stored = list(db.document_vector_embeddings.find().sort("chunkNumber", 1))
    assert [(row["documentId"], row["chunkNumber"]) for row in stored] == [("doc-7", n) for n in range(5)]
    assert (stored[0]["content_type"], stored[0]["locator"]) == ("text", {"page": 1})
    assert db.api_usage.count_documents({"project_id": "acme"}) == 3
    assert db.figure_summaries.count_documents({"_id": {"$regex": "^acme:"}}) == 2
    assert json.loads(out.read_text(encoding="utf-8"))[0]["page"] == 1
    assert list((settings.upload_dir / ".tmp").iterdir()) == []  # download and validated copy both removed


def test_cli_no_embed_makes_no_paid_call(tmp_path, report, settings, capsys):
    out = tmp_path / "exports" / "chunks.json"
    fake = FakeOpenAI()  # any call would fail the run
    code = export(report, "--document-id", "d", "--out", out, "--no-embed", "--max-vision-calls", "0", settings=settings, openai_client=fake)
    assert (code, fake.calls) == (0, [])
    assert all(row["chunkEmbedding"] == [] for row in json.loads(out.read_text(encoding="utf-8")))
    assert "OpenAI: 0 calls (none), 0 tokens, $0.000000" in capsys.readouterr().out


def test_cli_reports_refused_inputs(tmp_path, settings, capsys):
    notes = tmp_path / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    out = tmp_path / "o.json"
    assert export(notes, "--document-id", "d", "--out", out, settings=settings, openai_client=FakeOpenAI()) == 1
    assert "error: unsupported_file_type: " in capsys.readouterr().err
    assert export(tmp_path / "missing.pdf", "--document-id", "d", "--out", out, settings=settings) == 1
    assert "error: " in capsys.readouterr().err
    assert export("http://bucket.s3.amazonaws.com/a.pdf", "--document-id", "d", "--out", out, settings=settings) == 1
    assert "error: url_not_allowed: Only https URLs are accepted." in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "flags",
    [["--write-db"], ["--use-atlas", "--write-db", "--no-embed"], ["--max-vision-calls", "-1"]],
    ids=["write-db-needs-atlas", "write-db-needs-embeddings", "negative-cap"],
)
def test_cli_rejects_inconsistent_flags(settings, flags):
    with pytest.raises(SystemExit) as exited:
        export("x.pdf", "--document-id", "d", "--out", "o.json", *flags, settings=settings)
    assert exited.value.code == 2
