# Multimodal Extraction & Embedding Worker

A BullMQ worker service (`python -m app.worker`, run under `pm2`) that turns **PDF** (scanned pages are OCR'd automatically), **PNG/JPEG/WebP**, **Word (.docx)**, **PowerPoint (.pptx)**, **Excel (.xlsx)**, **plain text (.txt)** and **CSV (.csv)** files into rows of the partner's `document_vector_embeddings` collection (OpenAI `text-embedding-3-small`, 1536 dimensions), and writes a `gpt-4o-mini` summary of each document. Figures and scanned pages are described by a vision model first, so they are searchable too. There is no HTTP API.

## How a job runs

| Queue | Job name | Payload (`job.data`) |
|---|---|---|
| `pdf-embedding` | `embed-pdf` | `{tenantId, documentId, url, source?, building?}` |
| `image-ocr` | `ocr-image` | same |

Every job writes only to the tenant's database, `DOCUMENTATION_<tenantId>` (`TENANT_DB_PREFIX` + `tenantId`) on the shared cluster, and only to three collections:

| Collection | What the worker writes |
|---|---|
| `document_vector_embeddings` | the document's rows are replaced: `documentId` (string), `chunkNumber`, `chunkData`, `chunkEmbedding`, `createdAt`, `updatedAt`, `__v` |
| `documents` | only `embeddingStatus`, `documentParsedStatus`, `embeddingSkipReason` and `summary`, and only while `isDeleted` is not `true`. Rows are never inserted or deleted. |
| `api_usage` | one row per OpenAI call: `tenantId`, `documentId`, `model`, `operation` (`embedding`, `vision_summary`, `ocr`, `summary`), `input_tokens`, `output_tokens`, `total_tokens`, `estimated_cost_usd`, `status`, `date` (UTC `YYYY-MM-DD`), `ts` |

A job runs in four phases. Every job shares the worker's one MongoDB client (a small TLS pool made at startup and closed at shutdown), so no job pays the connection handshakes:

1. **Start**: the `documents` row must exist and not be deleted; it is marked `processing`.
2. **Work, no database access**: download the file from S3, validate it, extract text, tables and figures, then OCR scanned pages and describe figures in one pool of `VISION_CONCURRENCY` calls, then embed the chunks and summarise the document at the same time. The `api_usage` rows are buffered in memory.
3. **Commit**: replace the rows and mark the document `done`, save `summary` if it passed its quality gate, write the buffered `api_usage` rows.
4. **On failure**: mark the document `skipped` or `failed` and write the buffered `api_usage` rows.

| Outcome | `documents` | BullMQ |
|---|---|---|
| Success | `embeddingStatus: "done"`, `documentParsedStatus: true`, `summary` when usable | completed; returns `{documentId, tenantId, chunksCreated, summarySaved, counts, usage}` |
| The file, URL or job is refused (wrong type, damaged, malicious, nothing to extract, missing document) | `skipped`, `embeddingSkipReason` = the error code | failed, not retried |
| Standalone image that is blank, a QR code only, or has too little content (checked before any vision call) | `skipped` with `blank_image`, `qr_only` or `low_information` | failed, not retried |
| OpenAI still answers 429 after the SDK's retries | its previous status is put back; never `failed` | failed, retried after the job's backoff |
| OpenAI, MongoDB, S3 or ClamAV error | `failed` | failed, retried per the job's `attempts` |
| Job runs longer than `JOB_TIMEOUT_S` | `failed` | failed, not retried |

The summary is optional: if its call fails (rate limit, timeout, anything) or the answer is empty or a short refusal ("couldn't find", "no information", ...), the document is still `done` and `summary` is left as it was.

## 1. Install and configure

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env` (git-ignored; never commit it). Every variable is listed in `.env.example`; the ones you must set:

| Variable | What to put |
|---|---|
| `MONGODB_URI` | the shared cluster's URI (Atlas `mongodb+srv://...`) |
| `OPENAI_API_KEY` | required when `APP_ENV=prod` |
| `S3_ALLOWED_HOSTS` | host names file URLs may use, e.g. `my-bucket.s3.eu-west-1.amazonaws.com` (empty refuses every URL) |
| `REDIS_HOST`, `REDIS_PORT` | `127.0.0.1` and `6379` locally |

Defaults worth knowing: `TENANT_DB_PREFIX=DOCUMENTATION_`, `SUMMARY_MODEL=gpt-4o-mini`, `BULLMQ_CONCURRENCY=1`, `JOB_TIMEOUT_S=300`, `MAX_UPLOAD_MB=50`.

## 2. Run Redis locally

```powershell
docker run -d --name local-redis -p 6379:6379 redis:7-alpine
```

The worker uses plain host and port (no TLS, no password) and the key prefix `bull`.

## 3. Start the worker

Directly:

```powershell
.venv\Scripts\python -m app.worker
```

Under pm2 (`ecosystem.config.cjs`, autorestart, 30 s to finish running jobs on stop):

```powershell
$env:WORKER_PYTHON = ".venv\Scripts\python.exe"   # Linux default: .venv/bin/python
$env:WORKER_INSTANCES = "2"                       # worker processes; default 1
pm2 start ecosystem.config.cjs
pm2 logs multimodal-rag-worker
```

On startup the worker removes temp files a crashed run left in `<UPLOAD_DIR>/.tmp/` (only files older than `JOB_TIMEOUT_S`, so another instance's running job is never touched). It logs one JSON line per job (`job start`, `job complete`, `job fail`, `job timeout`) and never logs file URLs. SIGINT or SIGTERM lets running jobs finish, then closes both workers.

## 4. Test loop: push a job and check the database

Create a test document once, in `mongosh "<MONGODB_URI>"`:

```javascript
use DOCUMENTATION_TAMARA
db.documents.insertOne({ _id: ObjectId("6b0d0bbc2f451bbc14eef101"), name: "worker test", isDeleted: false })
```

Push jobs (`REDIS_HOST`, `REDIS_PORT` and `BULLMQ_PREFIX` are read from the shell, default `127.0.0.1:6379` and `bull`):

```powershell
.venv\Scripts\python -m scripts.enqueue_test_job --queue pdf-embedding --tenant-id TAMARA --document-id 6b0d0bbc2f451bbc14eef101 --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/report.pdf" --source s3 --building TowerA
.venv\Scripts\python -m scripts.enqueue_test_job --queue image-ocr --tenant-id TAMARA --document-id 6b0d0bbc2f451bbc14eef101 --url "https://my-bucket.s3.eu-west-1.amazonaws.com/docs/floorplan.png"
```

Check the result:

```javascript
use DOCUMENTATION_TAMARA
db.documents.findOne({ _id: ObjectId("6b0d0bbc2f451bbc14eef101") }, { embeddingStatus: 1, documentParsedStatus: 1, embeddingSkipReason: 1, summary: 1 })
db.document_vector_embeddings.countDocuments({ documentId: "6b0d0bbc2f451bbc14eef101" })
db.api_usage.find({ documentId: "6b0d0bbc2f451bbc14eef101" }, { operation: 1, model: 1, status: 1, total_tokens: 1, estimated_cost_usd: 1, date: 1 })
db.api_usage.aggregate([{ $group: { _id: { date: "$date", operation: "$operation" }, calls: { $sum: 1 }, cost: { $sum: "$estimated_cost_usd" } } }])
db.getCollectionNames()   // documents, document_vector_embeddings, api_usage: nothing else
```

A job always replaces the document's rows, so retries and re-queued files are safe. `api_usage` rows MongoDB refused are appended to `USAGE_FALLBACK_PATH` (replay: `mongoimport --uri "<MONGODB_URI>" --db DOCUMENTATION_<tenantId> --collection api_usage --file logs/usage_fallback.jsonl`; fixed `_id`s mean nothing is counted twice).

## Security checks on every file

Extension allowlist, safe file names, size caps, magic bytes, page and archive-size limits, decompression-bomb limits; PDFs with JavaScript, launch or form-submit actions are refused; Office files with VBA or Excel 4 macros, zip-slip part names or XML DTDs (XXE) are refused; URLs must be HTTPS on `S3_ALLOWED_HOSTS`, with no credentials, IP literals, local host names or redirects. Optional ClamAV: set `CLAMAV_HOST` and raise clamd's `StreamMaxLength` to at least `MAX_UPLOAD_MB`.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The suite is offline: settings never read `.env`, sockets cannot leave the machine, MongoDB is mongomock, OpenAI is a fake, BullMQ and Redis are mocked. The opt-in live smoke test in `tests/live/` runs only with `RUN_LIVE=1`.

## Evaluate one file offline

```powershell
.venv\Scripts\python -m scripts.export_partner_json report.pdf --document-id 6650f0c2e4b0a1b2c3d4e5f6 --out exports/report.json
```

Writes the file's `document_vector_embeddings` rows as Extended JSON without touching MongoDB (`--no-embed` skips the embeddings call, `--include-meta` adds page and locator).

## Share a clean copy

```powershell
git archive --format=zip --output=multimodal-rag-worker.zip HEAD
```

The zip holds committed files only: no `.env`, `.venv`, `uploads/`, `logs/` or local test folders.

## Production notes

- Set `APP_ENV=prod` and a real `OPENAI_API_KEY`.
- Scale with pm2 instances (`WORKER_INSTANCES`), not `BULLMQ_CONCURRENCY`: PyMuPDF work is serialised per process (`MUPDF_LOCK`). Each process runs both queues.
- Python cannot stop a running thread. A job past `JOB_TIMEOUT_S` is failed at once and its thread never commits, but a thread stuck inside PyMuPDF keeps the process's PDF lock: if `job timeout` lines keep appearing, `pm2 restart multimodal-rag-worker`.
- A worker killed mid-job (no time to finish after SIGTERM) leaves the document `processing`; BullMQ re-runs stalled jobs.
- An index on `document_vector_embeddings.documentId` in each tenant database keeps the replace fast.
