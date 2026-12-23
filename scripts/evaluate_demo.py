from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.evaluation import evaluate, load_dataset
from app.generation import answer_question
from app.ingestion import ingest_paths
from app.providers import _local_embeddings
from app.retrieval import HybridRetriever


def main() -> int:
    settings.openai_api_key = ""
    paths = [ROOT / "data/sample_docs/employee_handbook.md", ROOT / "data/sample_docs/engineering_runbook.md"]
    chunks = ingest_paths(paths, "recursive")
    index = HybridRetriever()
    index.add(chunks, _local_embeddings([chunk.text for chunk in chunks]))
    report = evaluate(lambda question: answer_question(index, question), load_dataset())
    summary = {key: value for key, value in report.items() if key != "rows"}
    print(json.dumps(summary, indent=2))
    failures = [row for row in report["rows"] if not row["correct"]]
    for row in failures:
        print(f"FAIL: {row['question']} (keyword recall={row['answer_keyword_recall']:.2f})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
