"""Unit tests for the NumPy cosine-similarity VectorIndex."""

from __future__ import annotations

import pytest

from src.document_processor import DocumentChunk
from src.vector_store import VectorIndex


def _make_chunk(idx: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"doc::chunk_{idx}",
        doc_id="doc.txt",
        doc_name="doc.txt",
        chunk_index=idx,
        page_numbers=(1,),
        text=text,
        char_count=len(text),
        word_count=len(text.split()),
    )


def test_vector_index_ranks_by_cosine_similarity() -> None:
    chunks = [
        _make_chunk(0, "Solar panels convert sunlight."),
        _make_chunk(1, "LFP batteries store 8 kWh."),
        _make_chunk(2, "Water pumps use inverters."),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.6, 0.8, 0.0],
    ]
    index = VectorIndex(chunks=chunks, embeddings=embeddings)
    assert index.size == 3
    assert index.dimension == 3

    result = index.search([0.0, 2.0, 0.0], top_k=2, min_similarity=0.5)
    assert len(result.hits) == 2
    assert result.hits[0].chunk.chunk_index == 1
    assert result.hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert result.hits[1].chunk.chunk_index == 2
    assert result.hits[1].score == pytest.approx(0.8, abs=1e-5)


def test_vector_index_filters_below_threshold() -> None:
    chunks = [_make_chunk(0, "Only chunk")]
    index = VectorIndex(chunks=chunks, embeddings=[[1.0, 0.0]])

    result = index.search([0.0, 1.0], top_k=3, min_similarity=0.3)
    assert result.hits == []
    assert result.max_score == pytest.approx(0.0, abs=1e-5)
    assert len(index.top_candidates([0.0, 1.0], top_k=1)) == 1


def test_vector_index_validates_dimensions() -> None:
    chunks = [_make_chunk(0, "Chunk")]
    index = VectorIndex(chunks=chunks, embeddings=[[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="dimension"):
        index.search([1.0, 0.0])
