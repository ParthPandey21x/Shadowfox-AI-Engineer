"""End-to-end tests for doczee RAG ingestion and grounded Q&A services."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.config import AppConfig
from src.services import answer_question, ingest_documents
from src.validators import ValidationError


def _fake_client() -> MagicMock:
    client = MagicMock()
    client.config = AppConfig(
        api_key="AIzaFake",
        model_name="gemini-3.8-flash",
        embedding_model="gemini-embedding-001",
    )

    def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
        vectors = []
        for t in texts:
            lowered = t.lower()
            if "battery" in lowered or "lfp" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "solar" in lowered or "pv" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    client.embed_texts.side_effect = embed_texts
    return client


def test_ingest_and_answer_question_grounded() -> None:
    client = _fake_client()
    client.embed_query.return_value = [1.0, 0.0, 0.0]
    client.generate_text.return_value = "LFP batteries support 4,000+ cycles [S1]."

    corpus = ingest_documents(
        files=[
            ("a.txt", b"LFP battery packs offer 4,000+ cycles at 80% depth of discharge."),
            ("b.txt", b"Solar PV panels generate DC power during daylight hours."),
        ],
        chunk_size=300,
        chunk_overlap=50,
        client=client,
    )
    assert corpus.total_documents == 2
    assert corpus.total_chunks == 2

    res = answer_question(
        query="How many cycles do LFP batteries support?",
        corpus=corpus,
        top_k=2,
        min_similarity=0.5,
        client=client,
    )
    assert res.grounded is True
    assert "[S1]" in res.answer
    assert len(res.retrieved_chunks) == 1
    assert res.retrieved_chunks[0].chunk.doc_name == "a.txt"
    client.generate_text.assert_called_once()


def test_answer_question_refuses_when_below_threshold() -> None:
    client = _fake_client()
    client.embed_query.return_value = [0.0, 0.0, 1.0]  # orthogonal to battery/solar chunks

    corpus = ingest_documents(
        files=[("a.txt", b"LFP battery packs offer 4,000+ cycles.")],
        chunk_size=300,
        chunk_overlap=50,
        client=client,
    )

    res = answer_question(
        query="What is the capital of France?",
        corpus=corpus,
        top_k=2,
        min_similarity=0.4,
        client=client,
    )
    assert res.grounded is False
    assert res.retrieved_chunks == []
    assert len(res.diagnostic_candidates) == 1
    assert "could not find relevant passages" in res.answer.lower()
    client.generate_text.assert_not_called()


def test_answer_question_requires_indexed_corpus() -> None:
    with pytest.raises(ValidationError, match="No documents are indexed"):
        answer_question("What is inside?", corpus=None, client=_fake_client())
