# Northstar · Internal Docs Hybrid RAG

A private-document question answering app with hybrid dense and BM25 retrieval, reciprocal-rank fusion, reranking, grounded generation, and source-level citation checks. It runs locally with an offline fallback and can run on Cloudflare Workers with Workers AI.

## What it does

- Ingests PDF, DOCX, Markdown, text, and HTML files.
- Supports fixed, recursive, and heading-aware chunking.
- Uses dense vectors and BM25 keyword search, then combines both ranked lists with weighted reciprocal-rank fusion.
- Uses Cloudflare Workers AI BGE embeddings, GLM-4.7 Flash generation, and BGE cross-encoder reranking on Workers.
- Rewrites queries, retries with the original question when the rewrite performs poorly, and includes retrieval diagnostics.
- Verifies each cited answer sentence against its cited passage with a Workers AI judge. Unsupported sentences are removed; if no cited claim is supported, the app abstains. Local mode uses an explicit lexical evidence fallback.
- Replaces an existing source when a file with the same name is uploaded again and keeps identical text from separate files so citation provenance is preserved.
- Protects document and question endpoints with a bearer token in the Cloudflare deployment.

## Run locally

```powershell
python -m pip install -e ".[test,local]"
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

Open `http://localhost:8000`. Local mode uses a deterministic lightweight embedding fallback and extractive answers without an API key. Set `OPENAI_API_KEY` in `.env` to use an OpenAI-compatible embedding and generation provider locally. The local index is saved to `data/index.json`.

## Cloudflare deployment

The Worker uses the existing `RAG_INDEX` KV binding and a Workers AI binding named `AI`. The first authenticated request upgrades legacy 128-dimension embeddings in the existing KV index to the current 768-dimension BGE model. The existing indexed document text and source metadata are retained during that migration.

The Cloudflare API is locked by default. Before deployment, set a strong token as a Worker secret:

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sync the locked dependencies. Pywrangler vendors the Python packages declared in `pyproject.toml`; plain Wrangler deploys do not.

```powershell
npx wrangler secret put RAG_ACCESS_TOKEN
uv sync --locked
uv run pywrangler deploy
```

Enter the token in the workspace header. The browser keeps it in `sessionStorage` for the current tab session. Rotate it with `wrangler secret put RAG_ACCESS_TOKEN` if it is exposed.

The dashboard, `/healthz`, and `/readyz` remain public. Readiness hides the indexed chunk count when authentication is required. `/v1/documents`, `/v1/ingest`, `/v1/ask`, and `/v1/evaluate` require the bearer token.

## API

- `GET /healthz` — liveness.
- `GET /readyz` — runtime and storage feature status.
- `GET /v1/documents` — source and chunk counts. Requires bearer token.
- `DELETE /v1/documents/{source}` — remove a source and its vectors. Requires bearer token.
- `POST /v1/ingest` — multipart upload with `files` and optional `chunk_strategy`. Requires bearer token.
- `POST /v1/ask` — JSON `{ "question": "...", "top_k": 12 }`. Requires bearer token.
- `POST /v1/evaluate` — run `data/eval/golden.jsonl` or another JSONL file under `data/eval`. Requires bearer token. Evaluation is currently local-only.

Uploads are limited to 10 files, 10 MB per file, 30 MB total, and 1,000 indexed chunks. The Cloudflare KV snapshot is capped at 20 MiB so writes fail clearly before crossing the platform’s single-value limit. This keeps the current one-namespace deployment bounded; a larger multi-user corpus should move chunk metadata and sparse search to D1 and vectors to Vectorize.

`data/sample_docs/` contains a small fictional handbook and engineering runbook. Upload both to try the app, then run the 60-question golden set. It includes answerable lookups and questions that should be refused. The report separates source recall, answer keyword recall, citation support, and abstention accuracy.

Run the sample benchmark without changing the app's saved index:

```powershell
python scripts/evaluate_demo.py
```

## Verify

```powershell
uv run --extra test --extra local pytest -q
node --check frontend\app.js
uv run pywrangler deploy --dry-run --outdir .wrangler\build
```

The unit/API suite runs without model credentials. The Pywrangler dry run vendors the declared Python dependencies and checks Worker bundling and bindings; live Workers AI inference and the remote KV migration require an authenticated Cloudflare deployment.

## Docker

```bash
docker compose up --build
```

The container runs the local FastAPI mode on port `8000` and persists its index under the mounted `data/` directory.
