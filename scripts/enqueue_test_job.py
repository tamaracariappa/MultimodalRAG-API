"""Push one test job onto a local BullMQ queue, as the partner's producer would.

    .venv\\Scripts\\python.exe -m scripts.enqueue_test_job --queue pdf-embedding --tenant-id TAMARA ^
        --document-id 6b0d0bbc2f451bbc14eef101 --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/report.pdf" ^
        --source s3 --building TowerA

Redis comes from REDIS_HOST and REDIS_PORT (default 127.0.0.1:6379) and the key prefix from
BULLMQ_PREFIX (default bull), read from the process environment only. The job name follows the
queue: pdf-embedding -> embed-pdf, image-ocr -> ocr-image.
"""

import argparse
import asyncio
import json
import os
import sys
from typing import Any

from bullmq import Queue

JOB_NAMES = {"pdf-embedding": "embed-pdf", "image-ocr": "ocr-image"}
# Failed jobs are retried twice with backoff, unless the worker marks them unrecoverable.
JOB_OPTIONS = {"attempts": 3, "backoff": {"type": "exponential", "delay": 5000}}


def build_job(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    """The job name for the queue and the payload the worker validates (BullMQJobPayload)."""
    payload: dict[str, Any] = {"tenantId": args.tenant_id, "documentId": args.document_id, "url": args.url, "source": args.source}
    if args.building is not None:
        payload["building"] = args.building
    return JOB_NAMES[args.queue], payload


async def enqueue(
    queue_name: str, job_name: str, payload: dict[str, Any], *, connection: dict[str, Any], prefix: str, queue_class: Any = Queue
) -> str:
    """Add the job and return its id; the queue's Redis connection is always closed."""
    queue = queue_class(queue_name, {"connection": connection, "prefix": prefix})
    try:
        job = await queue.add(job_name, payload, JOB_OPTIONS)
        return str(job.id)
    finally:
        await queue.close()


def main(argv: list[str] | None = None, *, queue_class: Any = Queue) -> int:
    args = _parser().parse_args(argv)
    job_name, payload = build_job(args)
    connection = {"host": os.getenv("REDIS_HOST", "127.0.0.1"), "port": int(os.getenv("REDIS_PORT", "6379"))}
    prefix = os.getenv("BULLMQ_PREFIX", "bull")
    job_id = asyncio.run(
        enqueue(args.queue, job_name, payload, connection=connection, prefix=prefix, queue_class=queue_class)
    )
    print(f"Enqueued job {job_id} ({job_name}) on {args.queue} at {connection['host']}:{connection['port']} (prefix {prefix})")
    print(json.dumps(payload, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.enqueue_test_job", description=__doc__.splitlines()[0])
    parser.add_argument("--queue", required=True, choices=sorted(JOB_NAMES))
    parser.add_argument("--tenant-id", default="TAMARA")
    parser.add_argument("--document-id", required=True, help="the partner document's ObjectId (24 hex)")
    parser.add_argument("--url", required=True, help="public https URL of the file")
    parser.add_argument("--source", default="", help="free text, e.g. s3")
    parser.add_argument("--building", default=None, help="optional; sent as a string")
    return parser


if __name__ == "__main__":
    sys.exit(main())
