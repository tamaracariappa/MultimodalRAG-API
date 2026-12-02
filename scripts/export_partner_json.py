"""Export one file as partner `document_vector_embeddings` rows (Extended JSON) for evaluation.

    .venv\\Scripts\\python.exe -m scripts.export_partner_json report.pdf --document-id 6650f0c2e4b0a1b2c3d4e5f6 --out exports/report.json

The input is a local .pdf, .docx, .pptx, .xlsx, .png, .jpg, .jpeg, .webp, .txt or .csv file, or a public
https URL (S3_ALLOWED_HOSTS), validated like a job's file. Nothing touches MongoDB: the run's
api_usage rows are appended to USAGE_FALLBACK_PATH (replay them into
DOCUMENTATION_<tenantId>.api_usage with mongoimport).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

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
from app.rag.usage import UsageContext, append_fallback
from app.validation.uploads import ValidatedUpload, validate_upload, validate_url


def main(
    argv: list[str] | None = None, *, settings: Settings | None = None, openai_client: Any = None, http_client: Any = None
) -> int:
    """Run the export and return the exit code; the keyword arguments are test seams."""
    args = _parser().parse_args(argv)
    settings = settings or Settings()
    ai = AIClient(settings, openai_client)
    ctx = UsageContext(tenant_id=args.tenant_id, document_id=args.document_id, client_tag="partner-export")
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
    finally:
        append_fallback(ctx.records, settings.usage_fallback_path)  # paid calls are logged, success or not
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_partner_extended_json(docs), encoding="utf-8")
    print(_report(result, ctx, len(docs), args.out))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.export_partner_json", description=__doc__.splitlines()[0])
    parser.add_argument("input", help="local file path or public https URL")
    parser.add_argument("--document-id", required=True, help="stored as documentId (a string)")
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write, e.g. exports/report.json")
    parser.add_argument("--tenant-id", default="TAMARA", help="tenantId stamped on the api_usage rows")
    parser.add_argument("--include-meta", action="store_true", help="add content_type, page and locator to each row")
    parser.add_argument("--no-embed", action="store_true", help="skip the embeddings call; chunkEmbedding is []")
    parser.add_argument("--max-vision-calls", type=_cap, default=None, help="default MAX_VISION_CALLS_PER_INGEST")
    return parser


def _cap(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def _validated(source: str, settings: Settings, http_client: Any) -> ValidatedUpload:
    """The input checked like a job's file, as a temp file the caller deletes."""
    if "://" in source:
        return validate_url(source, settings, http_client=http_client)
    with open(source, "rb") as stream:
        return validate_upload(Path(source).name, stream, settings)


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
