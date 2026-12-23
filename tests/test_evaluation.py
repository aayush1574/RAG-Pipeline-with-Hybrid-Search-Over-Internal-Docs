from pathlib import Path

import pytest

from app.config import settings
from app.evaluation import evaluate, load_dataset
from app.generation import answer_question
from app.ingestion import ingest_paths
from app.providers import _local_embeddings
from app.retrieval import HybridRetriever


def test_demo_corpus_passes_golden_evaluation(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "")
    root = Path(__file__).parents[1]
    paths = [root / "data/sample_docs/employee_handbook.md", root / "data/sample_docs/engineering_runbook.md"]
    chunks = ingest_paths(paths, "recursive")
    index = HybridRetriever()
    index.add(chunks, _local_embeddings([chunk.text for chunk in chunks]))
    report = evaluate(lambda question: answer_question(index, question), load_dataset())
    assert report["count"] == 60
    assert report["accuracy"] >= 0.95
    assert report["retrieval_recall"] >= 0.95
    assert report["citation_accuracy"] >= 0.95
    assert report["abstention_accuracy"] == 1.0


def test_evaluation_dataset_cannot_read_outside_eval_folder(tmp_path):
    outside = tmp_path / "private.jsonl"
    outside.write_text('{"question":"test"}', encoding="utf-8")
    with pytest.raises(ValueError, match="inside data/eval"):
        load_dataset(str(outside))
