# Multimodal Extraction & Embedding Plugin

Turns **PDF** (scanned pages are OCR'd automatically), **PNG/JPEG/WebP**, **Word (.docx)**, **PowerPoint (.pptx)** and **Excel (.xlsx)** files into rows of the partner's `document_vector_embeddings` collection (OpenAI `text-embedding-3-small`, 1536 dimensions). Figures and scanned pages are described by a vision model first, so they are searchable too.

Two entry points, one pipeline (`app/rag/partner_pipeline.py::ingest_document`):

| Entry point | Start | Input |
|---|---|---|
| BullMQ worker | `python -m app.worker` | queue `pdf-embedding` (job `embed-pdf`), queue `image-ocr` (job `ocr-image`) |
| HTTP API | `uvicorn app.main:create_app --factory --port 8000` | file upload or public HTTPS URL |

Both validate the file, extract it, summarise figures and OCR scanned pages (cached per tenant in `figure_summaries`), embed the chunks, then replace the document's rows and set `embeddingStatus` on the partner's `documents` row. Every OpenAI call is priced and logged in `api_usage`.

## 1. Install and configure

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env` (it is git-ignored; never commit it):

| Variable | What to put |
|---|---|
| `INGEST_API_KEYS` | one or more random keys of at least 32 characters, comma-separated (HTTP `X-API-Key`) |
| `MONGODB_URI`, `MONGODB_DB` | your Atlas URI; `MONGODB_DB=TAMARA` |
| `OPENAI_API_KEY` | required when `APP_ENV=prod` |
| `S3_ALLOWED_HOSTS` | host names file URLs may use, e.g. `my-bucket.s3.eu-west-1.amazonaws.com` (empty refuses every URL) |
| `PARTNER_USE_TENANT_DB` | `false` for local testing, `true` in production (see below) |
| `REDIS_HOST`, `REDIS_PORT` | `127.0.0.1` and `6379` locally |

**`PARTNER_USE_TENANT_DB`**

- `false` (default, local/dev): `documents`, `document_vector_embeddings` and `figure_summaries` are read and written in `MONGODB_DB` (`TAMARA`) for every tenant. Nothing outside `TAMARA` is ever touched.
- `true` (production): they live in a database named after each job's `tenantId`, as in the partner's deployment.
- `api_usage` always stays in `MONGODB_DB`.

## 2. Run Redis locally

```powershell
docker run -d --name local-redis -p 6379:6379 redis:7-alpine
```

A Redis already listening on `127.0.0.1:6379` works too. The worker uses plain host and port (no TLS, no password) and the key prefix `bull`.

## 3. Start the worker (and, optionally, the API)

```powershell
.venv\Scripts\python -m app.worker
.venv\Scripts\python -m uvicorn app.main:create_app --factory --port 8000
```

The worker logs one JSON line per job (`job start`, `job complete`, `job fail`) and never logs file URLs. Ctrl+C (or SIGTERM) lets running jobs finish, then closes both workers and the MongoDB connection.

## 4. Push test jobs and check the rows

Like production, a job only runs for a document that exists in `documents` and is not deleted. Create a test document once, in `mongosh "<MONGODB_URI>"`:

```javascript
use TAMARA
db.documents.insertOne({ _id: ObjectId("6b0d0bbc2f451bbc14eef101"), name: "worker test", isDeleted: false })
```

Push jobs (the job name follows the queue; `REDIS_HOST`, `REDIS_PORT` and `BULLMQ_PREFIX` are read from the shell environment, default `127.0.0.1:6379` and `bull`):

```powershell
.venv\Scripts\python -m scripts.enqueue_test_job --queue pdf-embedding --tenant-id TAMARA --document-id 6b0d0bbc2f451bbc14eef101 --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/report.pdf" --source s3 --building TowerA
.venv\Scripts\python -m scripts.enqueue_test_job --queue image-ocr --tenant-id TAMARA --document-id 6b0d0bbc2f451bbc14eef101 --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/floorplan.png"
```

Check the result in `mongosh`:

```javascript
db.document_vector_embeddings.countDocuments({ documentId: "6b0d0bbc2f451bbc14eef101" })
db.documents.findOne({ _id: ObjectId("6b0d0bbc2f451bbc14eef101") }, { embeddingStatus: 1, documentParsedStatus: 1, embeddingSkipReason: 1 })
```

| `embeddingStatus` | Meaning | BullMQ |
|---|---|---|
| `done` | rows replaced, `documentParsedStatus: true` | completed; return value `{documentId, tenantId, chunksCreated, counts, usage}` |
| `skipped` | the file, URL or job was refused; `embeddingSkipReason` holds the error code | failed without retries (`UnrecoverableError`) |
| `failed` | OpenAI, MongoDB, a file server or ClamAV failed | failed; retried per the job's `attempts` |

A job always replaces the document's rows, so retries and re-queued files are safe.

## HTTP API

Every `/api/v1` route needs `X-API-Key`. Errors use one envelope: `{"error": {"code", "message", "request_id", "details"}}`.

| Route | Success | Errors |
|---|---|---|
| `POST /api/v1/documents/ingest` (multipart: `file`, `document_id`, `tenant_id`=`TAMARA`, `force`=`false`, `max_vision_calls`) | **201** rows created | 400, 401, 404, 409, 500 |
| `POST /api/v1/documents/ingest-url` (JSON: `url`, `document_id`, `tenant_id`, `force`, `max_vision_calls`) | **201** rows created | 400, 401, 404, 409, 500 |
| `GET /api/v1/documents/{document_id}?tenant_id=` | **200** status and row count | 400, 401, 404, 500 |
| `DELETE /api/v1/documents/{document_id}?tenant_id=` | **200** rows removed | 400, 401, 409, 500 |
| `GET /api/v1/usage/summary` | **200** token and cost roll-ups | 400, 401, 500 |
| `GET /health` (no key) | **200** MongoDB answers | 500 |

- **400**: any invalid input, including FastAPI validation (never 422), unsupported, damaged, oversized or malicious files, malware, refused or broken URLs, and files with nothing to extract.
- **404**: the document is missing or deleted in `documents`.
- **409**: the document already has rows (send `force=true` to replace them: 201), or it is being processed.
- **500**: OpenAI, MongoDB, ClamAV (when configured) or a file server's 5xx; no internals are returned.

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/documents/ingest -H "X-API-Key: <key>" -F "document_id=6b0d0bbc2f451bbc14eef101" -F "file=@report.pdf"
```

Interactive docs: `http://127.0.0.1:8000/docs` (`ENABLE_DOCS=false` turns them off).

## Security checks on every file

Extension allowlist, safe file names, size caps, magic bytes, page and archive-size limits, decompression-bomb limits; PDFs with JavaScript, launch or form-submit actions are refused; Office files with VBA or Excel 4 macros, zip-slip part names or XML DTDs (XXE) are refused; URLs must be HTTPS on `S3_ALLOWED_HOSTS`, with no credentials, IP literals, local host names or redirects. Optional ClamAV: set `CLAMAV_HOST` (for example `docker run -d --name clamav -p 3310:3310 clamav/clamav:stable` and `CLAMAV_HOST=127.0.0.1`) and raise clamd's `StreamMaxLength` to at least `MAX_UPLOAD_MB`.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The suite is offline: settings never read `.env`, sockets cannot leave the machine, MongoDB is mongomock, OpenAI is a fake, BullMQ and Redis are mocked. Live smoke tests in `tests/live/` run only with `RUN_LIVE=1` and cost a few cents.

## 5. Share a clean copy

```powershell
git archive --format=zip --output=multimodal-rag-plugin.zip HEAD
```

The zip holds committed files only: no `.env`, `.venv`, `uploads/`, `logs/` or local test folders.

## Production notes

- Set `APP_ENV=prod`, `PARTNER_USE_TENANT_DB=true`, `ENABLE_DOCS=false` and a real `OPENAI_API_KEY`.
- Scale by running more `python -m app.worker` processes; each runs both queues with `BULLMQ_CONCURRENCY` jobs per queue. Raise `BULLMQ_LOCK_DURATION_MS` only if one job's thread can block longer than half of it.
- An index on `document_vector_embeddings.documentId` in each tenant database keeps replaces and deletes fast.
- A worker killed mid-job (no time to finish after SIGTERM) leaves the document `processing`. BullMQ re-runs stalled jobs and the worker ignores that flag; if a job was abandoned, re-queue it. Until then the HTTP ingest and DELETE routes answer 409 for that document.
- HTTP ingest is synchronous and can take minutes for large files: give the reverse proxy a long read timeout, or send large files through the queue.
- `scripts/export_partner_json.py` exports one file's rows as Extended JSON for evaluation, offline or against `MONGODB_DB`.
