from __future__ import annotations

import re
import json
from collections import defaultdict
from typing import Any

import numpy as np
try:
    from rank_bm25 import BM25Okapi
except ImportError:  # keeps the API importable before optional dependencies are installed
    class BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus
        def get_scores(self, query):
            query = set(query)
            return np.array([sum(token in query for token in doc) for doc in self.corpus], dtype=float)

try:
    from .config import settings
    from .ingestion import Chunk
    from .text_utils import query_tokens, tokenize
except ImportError:
    from config import settings
    from ingestion import Chunk
    from text_utils import query_tokens, tokenize


class HybridRetriever:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    def add(self, chunks: list[Chunk], vectors: list[list[float]] | None = None) -> None:
        self.chunks.extend(chunks)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks]) if self.chunks else None
        if vectors is not None:
            new = np.asarray(vectors, dtype=np.float32)
            self.embeddings = new if self.embeddings is None else np.vstack([self.embeddings, new])

    def replace_source(self, source: str, chunks: list[Chunk], vectors: list[list[float]] | None = None) -> None:
        """Replace one document atomically in the in-memory index."""
        keep = [i for i, chunk in enumerate(self.chunks) if chunk.source != source]
        old_chunks = [self.chunks[i] for i in keep]
        old_vectors = self.embeddings[keep] if self.embeddings is not None else None
        self.chunks = []
        self.embeddings = None
        self.bm25 = None
        if old_chunks:
            self.add(old_chunks, old_vectors.tolist() if old_vectors is not None else None)
        self.add(chunks, vectors)

    def remove_source(self, source: str) -> int:
        removed = sum(1 for chunk in self.chunks if chunk.source == source)
        self.replace_source(source, [])
        return removed

    def reembed(self, vectors: list[list[float]]) -> None:
        if len(vectors) != len(self.chunks):
            raise ValueError("Embedding count must match indexed chunks")
        self.embeddings = np.asarray(vectors, dtype=np.float32)

    def save(self, path) -> None:
        """Persist the index in a portable JSON file for single-process deployments."""
        payload = self.payload()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)

    def payload(self) -> dict:
        return {
            "chunks": [{"text": c.text, "source": c.source, "page": c.page,
                        "section": c.section, "chunk_index": c.chunk_index} for c in self.chunks],
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
        }

    def load_payload(self, payload: dict) -> None:
        chunks = [Chunk(**item) for item in payload.get("chunks", [])]
        embeddings = payload.get("embeddings") or None
        self.chunks = []
        self.embeddings = None
        self.bm25 = None
        self.add(chunks, embeddings)

    def load(self, path) -> None:
        if not path.exists():
            return
        self.load_payload(json.loads(path.read_text(encoding="utf-8")))

    def search(self, question: str, query_vector: list[float] | None = None, top_k: int | None = None,
               semantic_weight: float | None = None, sparse_weight: float | None = None) -> list[dict[str, Any]]:
        top_k = top_k or settings.top_k
        sw = settings.semantic_weight if semantic_weight is None else semantic_weight
        kw = settings.sparse_weight if sparse_weight is None else sparse_weight
        dense: list[int] = []
        dense_scores: dict[int, float] = {}
        if query_vector is not None and self.embeddings is not None and len(self.chunks):
            q = np.asarray(query_vector, dtype=np.float32)
            denom = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q)
            scores = np.divide(self.embeddings @ q, denom, out=np.zeros(len(self.chunks)), where=denom != 0)
            dense = [int(value) for value in np.argsort(-scores)[:top_k]]
            dense_scores = {idx: float(scores[idx]) for idx in dense}
        sparse: list[int] = []
        sparse_scores: dict[int, float] = {}
        if self.bm25 is not None:
            scores = self.bm25.get_scores(query_tokens(question))
            sparse = [int(value) for value in np.argsort(-scores) if scores[value] > 0][:top_k]
            sparse_scores = {idx: float(scores[idx]) for idx in sparse}
        fused: dict[int, float] = defaultdict(float)
        details: dict[int, dict[str, float]] = defaultdict(lambda: {"semantic_rank": 0, "sparse_rank": 0})
        for rank, idx in enumerate(dense, 1):
            fused[idx] += sw / (settings.rrf_k + rank)
            details[idx]["semantic_rank"] = rank
        for rank, idx in enumerate(sparse, 1):
            fused[idx] += kw / (settings.rrf_k + rank)
            details[idx]["sparse_rank"] = rank
        ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [{"id": i, "text": self.chunks[i].text, "source": self.chunks[i].source,
                 "page": self.chunks[i].page, "section": self.chunks[i].section,
                 "rrf_score": fused[i], "semantic_score": dense_scores.get(i, 0.0),
                 "sparse_score": sparse_scores.get(i, 0.0), **details[i]} for i in ordered]

    def rerank(self, question: str, results: list[dict[str, Any]], limit: int | None = None) -> list[dict[str, Any]]:
        limit = limit or settings.rerank_top_k
        query = set(query_tokens(question))
        for item in results:
            words = set(tokenize(item["text"]))
            item["rerank_score"] = len(query & words) / max(1, len(query))
            item["rerank_method"] = "lexical_fallback"
        return sorted(results, key=lambda item: (item["rerank_score"], item["rrf_score"]), reverse=True)[:limit]
