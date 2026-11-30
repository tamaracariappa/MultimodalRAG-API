"""Export one file as partner `document_vector_embeddings` rows (Extended JSON) for evaluation.

    .venv\\Scripts\\python.exe -m scripts.export_partner_json report.pdf --document-id 6650f0c2e4b0a1b2c3d4e5f6 --out exports/report.json

The input is a local path or a public https URL (S3_ALLOWED_HOSTS). Without --use-atlas nothing
touches MongoDB: api_usage rows are appended to USAGE_FALLBACK_PATH (replay them with mongoimport)
and figure summaries are not cached. --use-atlas uses MONGODB_URI and MONGODB_DB only, for
api_usage and figure_summaries; --write-db also replaces this document's rows in
MONGODB_DB.document_vector_embeddings. No other database is ever created.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import certifi
from bson import json_util
from pymongo import MongoClient

from app.config import Settings
from app.errors import AppError
from app.rag.openai_client import AIClient
from app.rag.partner_pipeline import (
    PartnerExtractionResult,
    embed_partner_chunks,
    extract_partner_chunks,
    partner_docs,
    to_partner_extended_json,
)
from app.rag.usage import UsageContext
from app.storage.document_reader import fetch_public_url
from app.storage.partner_store import PartnerTenantStore
from app.validation.uploads import ValidatedUpload, validate_upload


class JsonlLedger:
    """AIClient's ledger sink without MongoDB: one Extended JSON line per api_usage row."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def insert_usage(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json_util.dumps(record) + "\n")


def main(
    argv: list[str] | None = None,
    *,
    settings: Settings | None = None,
    openai_client: Any = None,
    mongo_client: Any = None,
    http_client: Any = None,
) -> int:
    """Run the export and return the exit code; the keyword arguments are test seams."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.write_db and not args.use_atlas:
        parser.error("--write-db needs --use-atlas")
    if args.write_db and args.no_embed:
        parser.error("--write-db needs embeddings; drop --no-embed")
    settings = settings or Settings()
    store = None
    if args.use_atlas:
        mongo = mongo_client or MongoClient(
            settings.mongodb_uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=5000, tz_aware=True
        )
        store = PartnerTenantStore(mongo, args.tenant_id, db_name=settings.mongodb_db, ops_db_name=settings.mongodb_db)
    ai = AIClient(settings, store or JsonlLedger(settings.usage_fallback_path), openai_client)
    ctx = UsageContext(project_id=args.tenant_id, source_id=args.document_id, client_tag="partner-export")
    try:
        upload = _validated(args.input, settings, http_client)
        try:
            result = extract_partner_chunks(
                upload.path,
                upload.filename,
                upload.file_type,
                settings=settings,
                ai=ai,
                ctx=ctx,
                cache_store=store,
                max_vision_calls=args.max_vision_calls,
            )
        finally:
            upload.path.unlink(missing_ok=True)
        if args.no_embed:
            vectors: list[list[float]] = [[] for _ in result.chunks]
            docs = partner_docs(result.chunks, vectors, document_id=args.document_id, include_meta=args.include_meta)
        else:
            docs = embed_partner_chunks(
                result.chunks, document_id=args.document_id, ai=ai, ctx=ctx, include_meta=args.include_meta
            )
    except AppError as exc:
        print(f"error: {exc.code}: {exc.detail}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.write_db:
        store.embeddings.delete_many({"documentId": args.document_id})
        if docs:
            store.embeddings.insert_many(docs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_partner_extended_json(docs), encoding="utf-8")
    print(_report(result, ctx, len(docs), args.out))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.export_partner_json", description=__doc__.splitlines()[0])
    parser.add_argument("input", help="local file path or public https URL")
    parser.add_argument("--document-id", required=True, help="stored as documentId (a string)")
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write, e.g. exports/report.json")
    parser.add_argument("--tenant-id", default="TAMARA", help="figure_summaries namespace and ledger project_id")
    parser.add_argument("--include-meta", action="store_true", help="add content_type, page and locator to each row")
    parser.add_argument("--no-embed", action="store_true", help="skip the embeddings call; chunkEmbedding is []")
    parser.add_argument("--use-atlas", action="store_true", help="api_usage and figure_summaries in MONGODB_DB")
    parser.add_argument("--write-db", action="store_true", help="also replace the rows in document_vector_embeddings")
    parser.add_argument("--max-vision-calls", type=_cap, default=None, help="default MAX_VISION_CALLS_PER_INGEST")
    return parser


def _cap(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def _validated(source: str, settings: Settings, http_client: Any) -> ValidatedUpload:
    """The input checked like an upload (PLAN.md §5.1 steps 2-6), as a temp file the caller deletes."""
    if "://" not in source:
        with open(source, "rb") as stream:
            return validate_upload(Path(source).name, stream, settings)
    path, filename = fetch_public_url(source, settings.upload_dir, settings, http_client=http_client)
    try:
        with path.open("rb") as stream:
            return validate_upload(filename, stream, settings)
    finally:
        path.unlink(missing_ok=True)


def _report(result: PartnerExtractionResult, ctx: UsageContext, rows: int, out: Path) -> str:
    counts = result.counts
    by_type = counts["by_type"]
    reasons = ", ".join(f"{reason} {n}" for reason, n in sorted(result.skips["by_reason"].items())) or "none"
    calls = ", ".join(f"{operation} {n}" for operation, n in sorted(Counter(r["operation"] for r in ctx.records).items()))
    tokens = sum(record["total_tokens"] for record in ctx.records)
    cost = sum(record["estimated_cost_usd"] for record in ctx.records)
    return "\n".join(
        [
            f"Chunks: {counts['chunks']} (text {by_type['text']}, table {by_type['table']}, figure {by_type['figure']})",
            "OCR pages: " + ", ".join(f"{name} {value}" for name, value in counts["ocr"].items()),
            "Figures: " + ", ".join(f"{name} {value}" for name, value in counts["figures"].items()),
            f"Figure skips: {reasons}",
            f"OpenAI: {len(ctx.records)} calls ({calls or 'none'}), {tokens:,} tokens, ${cost:.6f}",
            *(f"Warning: {warning}" for warning in result.warnings),
            f"Wrote {rows} rows to {out}",
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
