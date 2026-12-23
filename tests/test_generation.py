from app.generation import _assemble


def test_answer_abstains_when_citation_does_not_support_claim():
    response = _assemble(
        "What is the access process?",
        [{"text": "Employees request access through the security portal.", "source": "policy.md",
          "page": None, "section": None, "semantic_score": 0.4}],
        "Access is approved within two business days. [1]",
        {},
    )
    assert response["abstained"] is True
    assert response["citations"] == []


def test_supported_claim_keeps_inline_citation():
    response = _assemble(
        "How do employees request access?",
        [{"text": "Employees request access through the security portal.", "source": "policy.md",
          "page": 2, "section": "Access", "semantic_score": 0.4}],
        "Employees request access through the security portal. [1]",
        {},
    )
    assert response["abstained"] is False
    assert response["citations"][0]["supported"] is True
    assert response["citations"][0]["page"] == 2
