from __future__ import annotations

import json
import os
from pathlib import PurePosixPath

os.environ["CLOUDFLARE_WORKER"] = "1"

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response
from workers import asgi

from main import app, authenticate_request
from retrieval import HybridRetriever
from providers import worker_embed


@app.middleware("http")
async def cloudflare_request_runtime(request: Request, call_next):
    """Keep all mutable index state on this request, never on the shared isolate."""
    env = request.scope.get("env")
    request.state.env = env
    request.state.ai = getattr(env, "AI", None) if env is not None else None
    request.state.kv = getattr(env, "RAG_INDEX", None) if env is not None else None
    request.state.authenticated = False
    auth_value = getattr(env, "AUTH_REQUIRED", "true") if env is not None else "false"
    request.state.auth_required = str(auth_value).lower() not in {"0", "false", "no", "off"}

    is_api = request.url.path.startswith("/v1/")
    if is_api:
        try:
            authenticate_request(request)
            request.state.authenticated = True
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    current = HybridRetriever()
    current_documents: dict[str, int] = {}
    kv = request.state.kv
    if kv is not None and (is_api or request.url.path == "/readyz"):
        stored = await kv.get("index")
        if stored:
            current.load_payload(json.loads(str(stored)))
    request.state.retriever = current
    for chunk in current.chunks:
        current_documents[chunk.source] = current_documents.get(chunk.source, 0) + 1
    request.state.documents = current_documents

    migrated = False
    ai = request.state.ai
    if is_api and ai is not None and current.chunks:
        dimension = int(current.embeddings.shape[1]) if current.embeddings is not None and current.embeddings.ndim == 2 else 0
        if dimension != 768:
            current.reembed(await worker_embed(ai, [chunk.text for chunk in current.chunks]))
            migrated = True

    response = await call_next(request)
    if kv is not None and response.status_code < 300 and (
        request.url.path == "/v1/ingest" or
        (request.method == "DELETE" and request.url.path.startswith("/v1/documents/"))
    ):
        migrated = True
    if kv is not None and migrated:
        try:
            payload = json.dumps(current.payload(), ensure_ascii=False, separators=(",", ":"))
            if len(payload.encode("utf-8")) > 20 * 1024 * 1024:
                return JSONResponse({"detail": "The indexed corpus exceeds the safe KV snapshot limit; remove documents before adding more."}, status_code=413)
            await kv.put("index", payload)
        except Exception:
            return JSONResponse({"detail": "Index persistence failed. The previous stored index is intact; retry the request."}, status_code=503)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/v1/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/{path:path}")
async def static_assets(path: str, request: Request):
    env = request.scope.get("env")
    if env is None or not getattr(env, "ASSETS", None):
        return Response(status_code=404)
    asset_path = path or "index.html"
    if ".." in PurePosixPath(asset_path).parts:
        return Response(status_code=404)
    response = await env.ASSETS.fetch(f"https://assets.local/{asset_path}")
    return Response(content=await response.bytes(), status_code=response.status, headers=response.headers)


Default = asgi.entrypoint(app)
