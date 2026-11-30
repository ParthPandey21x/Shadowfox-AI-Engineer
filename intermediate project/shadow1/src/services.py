"""RAG ingestion, retrieval, and grounded Q&A orchestration service for doczee."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
)
from src.document_processor import (
    DocumentChunk,
    ExtractedDocument,
    chunk_document,
    extract_document,
)
from src.gemini_client import GeminiClient
from src.prompts import build_grounded_qa_prompt
from src.validators import (
    ValidationError,
    validate_chunk_params,
    validate_query,
    validate_retrieval_params,
)
from src.vector_store import RetrievedChunk, VectorIndex


class UploadedPayload(Protocol):
    """Protocol matching Streamlit UploadedFile or simple in-memory file tuples."""

    name: str

    def getvalue(self) -> bytes: ...


@dataclass
class IndexedCorpus:
    """Complete indexed knowledge base ready for semantic retrieval."""

    documents: list[ExtractedDocument]
    chunks: list[DocumentChunk]
    vector_index: VectorIndex
    chunk_size: int
    chunk_overlap: int
    embedding_model: str

    @property
    def total_documents(self) -> int:
        return len(self.documents)

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def total_words(self) -> int:
        return sum(doc.word_count for doc in self.documents)

    @property
    def embedding_dimension(self) -> int:
        return self.vector_index.dimension


@dataclass(frozen=True)
class QAResult:
    """Structured result returned by `answer_question`."""

    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    diagnostic_candidates: list[RetrievedChunk]
    grounded: bool
    top_similarity: float
    total_chunks_searched: int
    model_name: str
    embedding_model: str


def _resolve_client(client: GeminiClient | None) -> GeminiClient:
    """Return the supplied GeminiClient or construct a default instance."""
    return client if client is not None else GeminiClient()


def _dedupe_doc_id(filename: str, seen_names: dict[str, int]) -> str:
    """Create a deterministic unique doc_id even if duplicate filenames are uploaded."""
    count = seen_names.get(filename, 0) + 1
    seen_names[filename] = count
    return filename if count == 1 else f"{filename}#{count}"


def ingest_documents(
    files: list[tuple[str, bytes]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    client: GeminiClient | None = None,
) -> IndexedCorpus:
    """Extract text, chunk documents, generate embeddings, and build a VectorIndex."""
    if not files:
        raise ValidationError("Please upload at least one PDF, TXT, or Markdown document.")

    valid_size, valid_overlap = validate_chunk_params(chunk_size, chunk_overlap)
    gemini = _resolve_client(client)

    documents: list[ExtractedDocument] = []
    all_chunks: list[DocumentChunk] = []
    seen_names: dict[str, int] = {}

    for filename, payload in files:
        doc_id = _dedupe_doc_id(filename, seen_names)
        extracted = extract_document(filename=filename, data=payload, doc_id=doc_id)
        doc_chunks = chunk_document(
            extracted,
            chunk_size=valid_size,
            chunk_overlap=valid_overlap,
        )
        if not doc_chunks:
            raise ValidationError(
                f"Document '{filename}' did not produce any indexable chunks."
            )
        documents.append(extracted)
        all_chunks.extend(doc_chunks)

    chunk_texts = [chunk.text for chunk in all_chunks]
    embeddings = gemini.embed_texts(chunk_texts, task_type="RETRIEVAL_DOCUMENT")
    vector_index = VectorIndex(chunks=all_chunks, embeddings=embeddings)
    used_embed_model = getattr(
        gemini, "last_used_embedding_model", gemini.config.embedding_model
    )

    return IndexedCorpus(
        documents=documents,
        chunks=all_chunks,
        vector_index=vector_index,
        chunk_size=valid_size,
        chunk_overlap=valid_overlap,
        embedding_model=used_embed_model,
    )


def answer_question(
    query: str,
    corpus: IndexedCorpus | None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    chat_history: list[dict[str, str]] | None = None,
    client: GeminiClient | None = None,
) -> QAResult:
    """Run semantic retrieval and generate a strictly document-grounded answer."""
    if corpus is None or corpus.total_chunks == 0:
        raise ValidationError(
            "No documents are indexed yet. Upload and process at least one document first."
        )

    cleaned_query = validate_query(query)
    valid_top_k, valid_min_sim = validate_retrieval_params(top_k, min_similarity)
    gemini = _resolve_client(client)

    try:
        query_embedding = gemini.embed_query(
            cleaned_query, model=corpus.embedding_model
        )
    except TypeError:
        query_embedding = gemini.embed_query(cleaned_query)
    search_result = corpus.vector_index.search(
        query_embedding=query_embedding,
        top_k=valid_top_k,
        min_similarity=valid_min_sim,
    )
    diagnostic_candidates = corpus.vector_index.top_candidates(
        query_embedding=query_embedding,
        top_k=min(valid_top_k, corpus.total_chunks),
    )

    if not search_result.hits:
        refusal_message = (
            "I could not find relevant passages in your uploaded documents that meet the "
            f"similarity threshold ({valid_min_sim:.0%}; highest match was "
            f"{max(0.0, search_result.max_score):.0%}).\n\n"
            "Try rephrasing your question using terms from the document, lowering the "
            "minimum similarity threshold in Retrieval Settings, or uploading an additional "
            "source document."
        )
        return QAResult(
            query=cleaned_query,
            answer=refusal_message,
            retrieved_chunks=[],
            diagnostic_candidates=diagnostic_candidates,
            grounded=False,
            top_similarity=search_result.max_score,
            total_chunks_searched=search_result.total_chunks_searched,
            model_name=gemini.config.model_name,
            embedding_model=corpus.embedding_model,
        )

    payload = build_grounded_qa_prompt(
        query=cleaned_query,
        retrieved_chunks=search_result.hits,
        chat_history=chat_history,
    )
    answer_text = gemini.generate_text(
        user_prompt=payload.user_prompt,
        system_instruction=payload.system_instruction,
        temperature=0.2,
    )
    used_chat_model = getattr(gemini, "last_used_model", gemini.config.model_name)

    return QAResult(
        query=cleaned_query,
        answer=answer_text,
        retrieved_chunks=search_result.hits,
        diagnostic_candidates=diagnostic_candidates,
        grounded=True,
        top_similarity=search_result.max_score,
        total_chunks_searched=search_result.total_chunks_searched,
        model_name=used_chat_model,
        embedding_model=corpus.embedding_model,
    )
