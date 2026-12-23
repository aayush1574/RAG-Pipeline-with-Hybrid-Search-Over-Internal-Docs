from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from .ingestion import ingest_paths
except ImportError:
    from ingestion import ingest_paths


def load_dataset(path: str | None = None) -> list[dict[str, Any]]:
    root = Path("data/eval").resolve()
    source = Path(path or root / "golden.jsonl").resolve()
    if source.suffix.lower() != ".jsonl" or root not in source.parents:
        raise ValueError("Evaluation datasets must be JSONL files inside data/eval")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) > 100:
        raise ValueError("Evaluation datasets are limited to 100 questions per run")
    return rows


def _score_row(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    expected_sources = set(item.get("expected_sources", []))
    expected_abstain = bool(item.get("should_abstain", False))
    citations = response.get("citations", [])
    candidate_sources = {row.get("source") for row in response.get("retrieved_chunks", [])}
    citation_sources = {row.get("source") for row in citations}
    if expected_sources:
        source_recall = len(expected_sources & candidate_sources) / len(expected_sources)
        citation_source_recall = len(expected_sources & citation_sources) / len(expected_sources)
    else:
        source_recall = 1.0 if expected_abstain else 0.0
        citation_source_recall = 1.0 if expected_abstain else 0.0

    answer = str(response.get("answer", "")).lower()
    expected_keywords = [str(value).lower() for value in item.get("expected_keywords", [])]
    keyword_recall = (sum(1 for keyword in expected_keywords if keyword in answer) / len(expected_keywords)
                      if expected_keywords else (1.0 if expected_abstain and response.get("abstained") else 0.0))
    citation_accuracy = (sum(1 for row in citations if row.get("supported")) / len(citations)) if citations else 0.0
    abstention_correct = bool(response.get("abstained")) == expected_abstain
    content_correct = expected_abstain or (not response.get("abstained") and source_recall == 1.0 and keyword_recall >= 0.5)
    correct = abstention_correct and content_correct
    return {
        "question": item["question"],
        "correct": correct,
        "source_recall": round(source_recall, 3),
        "citation_source_recall": round(citation_source_recall, 3),
        "answer_keyword_recall": round(keyword_recall, 3),
        "citation_accuracy": round(citation_accuracy, 3),
        "expected_abstain": expected_abstain,
        "response": response,
    }


def evaluate(answer_fn, dataset: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [_score_row(item, answer_fn(item["question"])) for item in dataset]
    count = len(rows)
    positives = [row for row, item in zip(rows, dataset) if not item.get("should_abstain", False)]
    negatives = [row for row, item in zip(rows, dataset) if item.get("should_abstain", False)]
    return {
        "count": count,
        "accuracy": round(sum(row["correct"] for row in rows) / max(1, count), 3),
        "retrieval_recall": round(sum(row["source_recall"] for row in positives) / max(1, len(positives)), 3),
        "answer_keyword_recall": round(sum(row["answer_keyword_recall"] for row in positives) / max(1, len(positives)), 3),
        "citation_accuracy": round(sum(row["citation_accuracy"] for row in positives) / max(1, len(positives)), 3),
        "abstention_accuracy": round(sum(row["correct"] for row in negatives) / max(1, len(negatives)), 3),
        "rows": rows,
    }


def compare_strategies(paths: list[Path], answer_factory) -> dict[str, Any]:
    report = {}
    for strategy in ("fixed", "recursive", "semantic"):
        chunks = ingest_paths(paths, strategy)
        report[strategy] = {"chunks": len(chunks), "evaluation": evaluate(answer_factory(strategy), load_dataset())}
    return report
