from __future__ import annotations

import hmac
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from .config import settings
    from .evaluation import evaluate, load_dataset
    from .generation import answer_question, answer_question_worker
    from .ingestion import ingest_paths
    from .providers import embed, worker_embed
    from .retrieval import HybridRetriever
    from .schemas import AskRequest, EvaluationRequest
except ImportError:
    from config import settings
    from evaluation import evaluate, load_dataset
    from generation import answer_question, answer_question_worker
    from ingestion import ingest_paths
    from providers import embed, worker_embed
    from retrieval import HybridRetriever
    from schemas import AskRequest, EvaluationRequest

app = FastAPI(title="Internal Docs Hybrid RAG", version="2.0.0")
retriever = HybridRetriever()
documents: dict[str, int] = {}
index_path = settings.data_dir / "index.json"
retriever.load(index_path)
for chunk in retriever.chunks:
    documents[chunk.source] = documents.get(chunk.source, 0) + 1


@app.middleware("http")
async def bound_upload_request_size(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/v1/ingest":
        try:
            content_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            content_length = 0
        allowed = (settings.max_total_upload_mb + 1) * 1024 * 1024
        if content_length > allowed:
            return JSONResponse({"detail": f"Request exceeds the {settings.max_total_upload_mb} MB upload limit"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/v1/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def runtime_retriever(request: Request) -> HybridRetriever:
    return getattr(request.state, "retriever", retriever)


def runtime_documents(request: Request) -> dict[str, int]:
    return getattr(request.state, "documents", documents)


def authenticate_request(request: Request) -> None:
    env = getattr(request.state, "env", None)
    if env is not None:
        required_value = getattr(env, "AUTH_REQUIRED", "true")
        required = str(required_value).lower() not in {"0", "false", "no", "off"}
        secret = str(getattr(env, "RAG_ACCESS_TOKEN", "") or "")
    else:
        required = settings.auth_required
        secret = settings.access_token
    if not required:
        return
    if not secret:
        raise HTTPException(503, "API authentication is required but RAG_ACCESS_TOKEN is not configured")
    authorization = request.headers.get("authorization", "")
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.strip(), secret):
        raise HTTPException(401, "A valid bearer token is required", headers={"WWW-Authenticate": "Bearer"})


def protected(request: Request) -> None:
    if not getattr(request.state, "authenticated", False):
        authenticate_request(request)


@app.get("/healthz", tags=["operations"])
def healthz():
    return {"status": "ok"}


@app.get("/readyz", tags=["operations"])
def readyz(request: Request):
    current = runtime_retriever(request)
    env = getattr(request.state, "env", None)
    auth_required = bool(getattr(request.state, "auth_required", settings.auth_required))
    return {
        "status": "ready",
        "indexed_chunks": None if auth_required else len(current.chunks),
        "provider_configured": bool(getattr(request.state, "ai", None) or settings.openai_api_key),
        "features": {
            "query_rewrite": bool(getattr(request.state, "ai", None) or settings.openai_api_key),
            "workers_ai": bool(getattr(request.state, "ai", None)),
            "reranking": bool(getattr(request.state, "ai", None)),
            "persistent_index": bool(getattr(request.state, "kv", None)) or env is None,
            "auth_required": auth_required,
            "storage": "cloudflare_kv" if getattr(request.state, "kv", None) is not None else "local_json",
        },
    }


@app.get("/v1/documents", dependencies=[Depends(protected)])
def list_documents(request: Request):
    current = runtime_retriever(request)
    current_documents = runtime_documents(request)
    return {"documents": [{"source": key, "chunks": value} for key, value in sorted(current_documents.items())],
            "total_chunks": len(current.chunks)}


@app.delete("/v1/documents/{source}", dependencies=[Depends(protected)])
def delete_document(source: str, request: Request):
    current_documents = runtime_documents(request)
    if source not in current_documents:
        raise HTTPException(404, "Document not found")
    current = runtime_retriever(request)
    removed_chunks = current.remove_source(source)
    current_documents.pop(source, None)
    if getattr(request.state, "env", None) is None:
        current.save(index_path)
    return {"removed": source, "removed_chunks": removed_chunks, "total_chunks": len(current.chunks)}


@app.post("/v1/ingest", dependencies=[Depends(protected)])
async def ingest(request: Request, files: list[UploadFile] = File(...), chunk_strategy: str | None = None):
    if not files or len(files) > settings.max_upload_files:
        raise HTTPException(400, f"Upload between 1 and {settings.max_upload_files} files")
    if chunk_strategy is not None and chunk_strategy.lower() not in {"fixed", "recursive", "semantic"}:
        raise HTTPException(422, "chunk_strategy must be fixed, recursive, or semantic")
    work_dir = Path(tempfile.mkdtemp(prefix="rag-upload-"))
    paths: list[Path] = []
    source_by_path: dict[Path, str] = {}
    total_bytes = 0
    try:
        seen_names: set[str] = set()
        max_file_bytes = settings.max_upload_mb * 1024 * 1024
        max_total_bytes = settings.max_total_upload_mb * 1024 * 1024
        for upload in files:
            raw_name = (upload.filename or "document").replace("\\", "/")
            original_name = PureWindowsPath(raw_name).name
            original_name = re.sub(r"[\x00-\x1f]", "", Path(original_name).name).strip()[:180]
            suffix = Path(original_name).suffix.lower()
            if not original_name or original_name in {".", ".."}:
                raise HTTPException(400, "Each upload must have a valid filename")
            if original_name.lower() in seen_names:
                raise HTTPException(400, f"Duplicate filename in upload: {original_name}")
            seen_names.add(original_name.lower())
            if suffix not in {".pdf", ".txt", ".md", ".html", ".htm", ".docx"}:
                raise HTTPException(400, f"Unsupported file type: {suffix or '(none)'}")

            path = work_dir / f"{uuid4().hex}{suffix}"
            file_bytes = 0
            with path.open("wb") as output:
                while True:
                    block = await upload.read(64 * 1024)
                    if not block:
                        break
                    file_bytes += len(block)
                    total_bytes += len(block)
                    if file_bytes > max_file_bytes:
                        raise HTTPException(413, f"{original_name} exceeds the {settings.max_upload_mb} MB per-file limit")
                    if total_bytes > max_total_bytes:
                        raise HTTPException(413, f"Combined uploads exceed the {settings.max_total_upload_mb} MB limit")
                    output.write(block)
            paths.append(path)
            source_by_path[path] = original_name

        try:
            chunks = ingest_paths(paths, chunk_strategy)
        except Exception as exc:
            raise HTTPException(400, f"Could not parse uploaded documents: {str(exc)[:240]}") from exc
        if not chunks:
            raise HTTPException(400, "No text could be extracted from the uploaded files")
        for chunk in chunks:
            chunk.source = source_by_path.get(work_dir / chunk.source, chunk.source)
        grouped: dict[str, list] = {}
        for chunk in chunks:
            grouped.setdefault(chunk.source, []).append(chunk)

        current = runtime_retriever(request)
        current_documents = runtime_documents(request)
        projected = len(current.chunks) - sum(1 for chunk in current.chunks if chunk.source in grouped) + len(chunks)
        if projected > settings.max_index_chunks:
            raise HTTPException(413, f"Index would exceed the {settings.max_index_chunks} chunk limit")
        ai = getattr(request.state, "ai", None)
        try:
            vectors = await worker_embed(ai, [chunk.text for chunk in chunks]) if ai is not None else embed([chunk.text for chunk in chunks])
        except Exception as exc:
            raise HTTPException(502, "The embedding provider could not process this upload") from exc
        vector_offset = 0
        for source, source_chunks in grouped.items():
            source_vectors = vectors[vector_offset:vector_offset + len(source_chunks)]
            current.replace_source(source, source_chunks, source_vectors)
            vector_offset += len(source_chunks)
        current_documents.clear()
        for chunk in current.chunks:
            current_documents[chunk.source] = current_documents.get(chunk.source, 0) + 1
        if getattr(request.state, "env", None) is not None:
            import json
            estimated_size = len(json.dumps(current.payload(), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if estimated_size > 20 * 1024 * 1024:
                raise HTTPException(413, "The indexed corpus exceeds the safe KV snapshot limit; remove documents before adding more.")
        if getattr(request.state, "env", None) is None:
            current.save(index_path)
        return {"indexed_chunks": len(chunks), "replaced_documents": sorted(grouped),
                "documents": [{"source": key, "chunks": value} for key, value in sorted(current_documents.items())],
                "total_chunks": len(current.chunks)}
    finally:
        for upload in files:
            await upload.close()
        shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/v1/ask", dependencies=[Depends(protected)])
async def ask(request: Request, body: AskRequest):
    try:
        current = runtime_retriever(request)
        ai = getattr(request.state, "ai", None)
        if ai is not None:
            return await answer_question_worker(current, ai, body.question, body.top_k,
                                                body.semantic_weight, body.sparse_weight)
        return answer_question(current, body.question, body.top_k, body.semantic_weight, body.sparse_weight)
    except RuntimeError as exc:
        cause = exc.__cause__
        status = getattr(cause, "status", getattr(cause, "status_code", None)) if cause else None
        code = getattr(cause, "code", None) if cause else None
        print(f"RAG model pipeline failed: {str(exc)}; provider_status={status}; provider_code={code}")
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        cause = exc.__cause__
        status = getattr(cause, "status", getattr(cause, "status_code", None)) if cause else None
        code = getattr(cause, "code", None) if cause else None
        print(f"RAG request failed: {type(exc).__name__}; provider_status={status}; provider_code={code}")
        raise HTTPException(502, "The model provider could not complete this question") from exc


@app.post("/v1/evaluate", dependencies=[Depends(protected)])
def run_evaluation(request: Request, body: EvaluationRequest):
    current = runtime_retriever(request)
    if getattr(request.state, "ai", None) is not None:
        raise HTTPException(501, "Evaluation endpoint currently runs only in local mode")
    try:
        return evaluate(lambda question: answer_question(current, question), load_dataset(body.dataset_path))
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


frontend = Path(__file__).parent.parent / "frontend"
if frontend.exists() and os.getenv("CLOUDFLARE_WORKER") != "1":
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
