"""Unit tests for grounded RAG prompt builders."""

from __future__ import annotations

from src.document_processor import DocumentChunk
from src.prompts import build_grounded_qa_prompt
from src.vector_store import RetrievedChunk


def test_build_grounded_qa_prompt_includes_citations_and_strict_rules() -> None:
    hits = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="guide.pdf::chunk_1",
                doc_id="guide.pdf",
                doc_name="guide.pdf",
                chunk_index=0,
                page_numbers=(2,),
                text="Static transfer switch isolates within 16 milliseconds.",
                char_count=56,
                word_count=8,
            ),
            score=0.91,
            rank=1,
        )
    ]

    payload = build_grounded_qa_prompt(
        query="How fast does the switch isolate?",
        retrieved_chunks=hits,
        chat_history=[{"question": "What system is this?", "answer": "A solar microgrid."}],
    )

    assert "ONLY source of truth" in payload.system_instruction
    assert "could not find enough evidence" in payload.system_instruction
    assert "[S1] Source: guide.pdf | Chunk #1 | p. 2 | Similarity: 91.0%" in payload.user_prompt
    assert "16 milliseconds" in payload.user_prompt
    assert "What system is this?" in payload.user_prompt
