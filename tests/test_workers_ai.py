import asyncio

from app.generation import answer_question_worker
from app.ingestion import Chunk
from app.providers import worker_embed
from app.retrieval import HybridRetriever


class FakeAI:
    def __init__(self):
        self.models = []

    async def run(self, model, payload):
        self.models.append(model)
        if model == "@cf/baai/bge-base-en-v1.5":
            texts = payload["text"]
            if isinstance(texts, str):
                texts = [texts]
            return {"data": [[1.0] * 768 for _ in texts]}
        if model == "@cf/baai/bge-reranker-base":
            return {"response": [{"id": index, "score": 0.92 - index * 0.1}
                                  for index in range(len(payload["contexts"]))]}
        messages = payload["messages"]
        system = messages[0]["content"]
        if "Rewrite the question" in system:
            return {"response": messages[1]["content"]}
        if "You verify whether claims" in system:
            return {"response": '{"results":[{"pair":0,"supported":true,"score":0.96}]}' }
        return {"response": "Employees request access through the security portal. [1]"}


def test_workers_ai_embedding_shape_and_answer_verification():
    ai = FakeAI()
    vectors = asyncio.run(worker_embed(ai, ["first chunk", "second chunk"]))
    assert len(vectors) == 2
    assert len(vectors[0]) == 768

    retriever = HybridRetriever()
    retriever.add([Chunk("Employees request access through the security portal.", "policy.md")], [[1.0] * 768])
    answer = asyncio.run(answer_question_worker(retriever, ai, "How do employees request access?"))
    assert answer["abstained"] is False
    assert answer["retrieval_trace"]["reranker_active"] is True
    assert answer["retrieval_trace"]["citation_verifier_active"] is True
    assert answer["citations"][0]["supported"] is True
    assert "@cf/zai-org/glm-4.7-flash" in ai.models
