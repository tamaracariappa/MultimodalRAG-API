# Multimodal Extraction & Embedding Worker

![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg) ![Tests](https://img.shields.io/badge/tests-422%20passing-brightgreen.svg) ![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen.svg)

A Python BullMQ worker service (`python -m app.worker`) that extracts text, tables, figures, and scanned pages from uploaded documents, generates vector embeddings and summaries using OpenAI, and writes them to tenant-isolated MongoDB databases. There is no HTTP API—the worker listens to BullMQ queues and processes jobs asynchronously.

---

## Why This Project Is Useful

This worker turns messy, multi-format enterprise files into clean, searchable RAG chunks while staying fast and memory-safe on constrained containers (such as Kubernetes/EKS pods).

* **Broad format support:** Handles **PDF** (digital and scanned), **PNG / JPEG / WebP**, **Word (`.docx`)**, **PowerPoint (`.pptx`)**, **Excel (`.xlsx`)**, **plain text (`.txt`)**, and **CSV (`.csv`)** files.
* **Multimodal Vision & OCR:** Automatically detects scanned PDF pages for verbatim Markdown OCR and describes charts, diagrams, schematics, and real-world photographs using `gpt-6.1-terra` with `VISION_REASONING_EFFORT=none` for fast, predictable output without hidden reasoning-token overhead.
* **Fast, low-memory PDF & image pipeline:**
  * Disables PyMuPDF's ONNX layout engine (`use_layout=False`) and skips table/vector scans on prose-only pages.
  * Flushes MuPDF's internal C cache (`store_shrink(100)`) after every page to keep RAM flat on 200+ page PDFs.
  * Uses Pillow JPEG draft decoding, in-place EXIF rotation, and downscaling before RGBA conversion to prevent memory spikes on large images.
  * Runs Vision calls concurrently in a bounded thread pool (`VISION_CONCURRENCY`) while serializing pixel rendering, and runs chunk embedding + document summarization in parallel.
  * Reuses a single pooled MongoDB client across all jobs and deduplicates identical same-page fallback chunks before embedding.
* **Built-in file security:** Enforces extension allowlists, magic-byte validation, S3 host allowlisting, decompression-bomb/zip-bomb caps, PDF JavaScript/action blocking, Office macro/XXE rejection, and optional ClamAV scanning.
* **Full cost & usage tracking:** Logs every OpenAI call (`embedding`, `vision_summary`, `ocr`, `summary`) with token counts and estimated USD cost to `api_usage`, with automatic JSONL fallback if MongoDB is temporarily unreachable.

---

## How a Job Works

The worker listens to BullMQ queues (`pdf-embedding` / `image-ocr`) expecting payloads of `{tenantId, documentId, url, source?, building?}` and writes exclusively to the tenant's database (`DOCUMENTATION_<tenantId>`):

| Collection | Purpose |
| :--- | :--- |
| `document_vector_embeddings` | Atomically replaces the document's chunks (`documentId`, `chunkNumber`, `chunkData`, `chunkEmbedding`, timestamps, `__v`). |
| `documents` | Updates `embeddingStatus`, `documentParsedStatus`, `embeddingSkipReason`, and `summary` (only if `isDeleted` is not `true`). |
| `api_usage` | Records one ledger row per OpenAI API call with token usage, latency, status, and estimated cost. |

### Job Lifecycle

1. **Start:** Verifies the `documents` row exists and is not deleted, then marks it `processing`.
2. **Process (no DB held open):** Downloads the file from S3, validates it, extracts prose/tables/figures, runs OCR and figure descriptions concurrently (prioritizing the largest figures up to `MAX_VISION_CALLS_PER_INGEST`), deduplicates chunks, and generates embeddings (`text-embedding-3-small`, 1536 dims) and a document summary (`gpt-4o-mini`) in parallel.
3. **Commit:** Replaces the document's vector rows, marks the document `done`, saves the summary (if usable), and flushes buffered `api_usage` rows.
4. **Failure handling:** Permanent input errors (corrupt, unsupported, empty, blank/QR-only image) mark the document `skipped` with a reason code and do not retry. Rate limits (`429`) restore the previous status for BullMQ backoff retry; transient upstream errors mark `failed` and retry per queue policy.

---

## Getting Started

### Prerequisites

* Python 3.11+
* Redis 7+ (for BullMQ)
* MongoDB (Atlas or local)
* OpenAI API key

### 1. Install & Configure

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Edit `.env` (git-ignored; never commit it) with your required values:

| Variable | Description |
| :--- | :--- |
| `MONGODB_URI` | MongoDB connection string (`mongodb+srv://...`) |
| `OPENAI_API_KEY` | OpenAI API key (required when `APP_ENV=prod`) |
| `S3_ALLOWED_HOSTS` | Comma-separated allowed S3 hostnames (empty rejects all URLs) |
| `REDIS_HOST`, `REDIS_PORT` | Redis host and port (`127.0.0.1` and `6379` locally) |

Key defaults in `app/config.py` / `.env.example`:

* `VISION_MODEL=gpt-6.1-terra`, `VISION_DETAIL=high`, `VISION_REASONING_EFFORT=none`
* `VISION_CONCURRENCY=8`, `MAX_VISION_CALLS_PER_INGEST=40` (tunable per deployment)
* `SUMMARY_MODEL=gpt-4o-mini`, `EMBEDDING_MODEL=text-embedding-3-small` (`1536` dims)
* `MAX_UPLOAD_MB=50`, `MAX_CSV_ROWS=2000`, `MAX_CSV_CHUNKS=200`, `JOB_TIMEOUT_S=300`

### 2. Start Redis Locally

```powershell
docker run -d --name local-redis -p 6379:6379 redis:7-alpine
```

### 3. Run the Worker

Directly:

```powershell
.venv\Scripts\python -m app.worker
```

Under PM2 (`ecosystem.config.cjs`):

```powershell
$env:WORKER_PYTHON = ".venv\Scripts\python.exe"   # Linux default: .venv/bin/python
$env:WORKER_INSTANCES = "1"
pm2 start ecosystem.config.cjs
pm2 logs multimodal-rag-worker
```

### 4. Enqueue a Test Job

Insert a test record in `DOCUMENTATION_<tenantId>.documents`, then push a job:

```powershell
.venv\Scripts\python -m scripts.enqueue_test_job `
  --queue pdf-embedding `
  --tenant-id TAMARA `
  --document-id 6b0d0bbc2f451bbc14eef101 `
  --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/report.pdf"
```

### 5. Run the Test Suite

All 422 unit tests run completely offline (mocked MongoDB, Redis/BullMQ, and OpenAI; `.env` is ignored):

```powershell
.venv\Scripts\python -m pytest -q
```

To evaluate a single file locally without touching MongoDB:

```powershell
.venv\Scripts\python -m scripts.export_partner_json report.pdf --document-id 6650f0c2e4b0a1b2c3d4e5f6 --out exports/report.json
```

---

## Production & Kubernetes (EKS) Notes

* **Set `VISION_REASONING_EFFORT=none`** (do not use `minimal`, which `gpt-6.1-terra` rejects with HTTP 400).
* **Graceful shutdown:** Set `terminationGracePeriodSeconds` on your Deployment/Rollout to match `JOB_TIMEOUT_S` (e.g., `600`) so in-flight 200-page jobs finish draining during deployments or scheduled maintenance.
* **Single-thread native defaults:** The worker sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `ORT_DISABLE_TELEMETRY=1` at startup. On read-only containers, mount a writable `/tmp` `emptyDir` and set `HOME=/tmp`.
* **Scaling:** Scale horizontally with additional worker pods or PM2 instances (`WORKER_INSTANCES`) rather than raising `BULLMQ_CONCURRENCY`, because PyMuPDF calls are serialized per process (`MUPDF_LOCK`).
* **MongoDB indexing:** Maintain an index on `document_vector_embeddings.documentId` in each tenant database to keep chunk replacement fast.

---

## Getting Help & Contributing

* **Configuration reference:** See [`.env.example`](.env.example) for all supported environment variables and defaults.
* **Test helpers & scripts:** See [`scripts/`](scripts/) for job enqueueing and offline JSON export utilities.
* **Contributing:** Create a feature branch off `dev`, keep commits atomic, and ensure `.venv\Scripts\python -m pytest -q` passes with no regressions before opening a pull request.
* **Clean archive:** To package committed files only (excluding `.env`, `.venv`, and local test folders), run `git archive --format=zip --output=multimodal-rag-worker.zip HEAD`.