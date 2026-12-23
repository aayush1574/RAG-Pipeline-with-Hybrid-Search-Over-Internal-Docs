from app.ingestion import chunk_text, deduplicate, Chunk, extract_document, ingest_paths


def test_all_chunking_strategies():
    text = "# One\n\nalpha beta\n\n# Two\n\ngamma delta"
    assert chunk_text(text, "fixed", 10, 2)
    assert chunk_text(text, "recursive", 20, 3)
    assert chunk_text(text, "semantic", 20, 0)


def test_deduplication_preserves_cross_document_provenance():
    chunks = [Chunk("same", "a"), Chunk("same", "b"), Chunk("different", "c")]
    assert len(deduplicate(chunks)) == 3
    assert len(deduplicate([Chunk("same", "a"), Chunk("same", "a")])) == 1


def test_markdown_headings_are_saved_as_chunk_sections(tmp_path):
    path = tmp_path / "handbook.md"
    path.write_text("# Access\nEmployees use the security portal.\n\n# Support\nContact the help desk.", encoding="utf-8")
    chunks = ingest_paths([path], "recursive")
    assert [chunk.section for chunk in chunks] == ["Access", "Support"]
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_html_extraction_ignores_script_and_style(tmp_path):
    path = tmp_path / "policy.html"
    path.write_text("<h2>Access</h2><p>Use the portal.</p><script>ignore secrets</script><style>hidden</style>", encoding="utf-8")
    text = extract_document(path)[0][0]
    assert "Use the portal." in text
    assert "ignore secrets" not in text
    assert "hidden" not in text
