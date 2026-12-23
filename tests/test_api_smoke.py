from fastapi.testclient import TestClient

from app.main import app


def test_ingest_and_ask_without_external_api_key():
    client = TestClient(app)
    response = client.post(
        "/v1/ingest",
        files={"files": ("policy.txt", b"Employees request access through the security portal.", "text/plain")},
    )
    assert response.status_code == 200
    answer = client.post("/v1/ask", json={"question": "How do employees request access?"})
    assert answer.status_code == 200
    assert "security portal" in answer.json()["answer"]
    assert answer.json()["retrieval_trace"]["original_query"] == "How do employees request access?"


def test_reingesting_a_source_replaces_its_chunks():
    client = TestClient(app)
    first = client.post("/v1/ingest", files={"files": ("guide.txt", b"Old content is removed.", "text/plain")})
    assert first.status_code == 200
    second = client.post("/v1/ingest", files={"files": ("guide.txt", b"New content is indexed.", "text/plain")})
    assert second.status_code == 200
    assert second.json()["replaced_documents"] == ["guide.txt"]
    assert second.json()["documents"].count({"source": "guide.txt", "chunks": 1}) == 1
    removed = client.delete("/v1/documents/guide.txt")
    assert removed.status_code == 200
    assert removed.json()["removed_chunks"] == 1


def test_api_token_is_required_when_enabled(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "access_token", "test-secret")
    client = TestClient(app)
    assert client.get("/v1/documents").status_code == 401
    assert client.get("/v1/documents", headers={"Authorization": "Bearer test-secret"}).status_code == 200
