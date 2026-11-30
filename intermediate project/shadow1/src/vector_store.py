"""In-memory cosine-similarity vector store for retrieved document chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.document_processor import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A document chunk paired with its cosine similarity score and rank."""

    chunk: DocumentChunk
    score: float
    rank: int


@dataclass(frozen=True)
class SearchResult:
    """Retrieval results plus similarity diagnostics across the corpus."""

    hits: list[RetrievedChunk]
    max_score: float
    total_chunks_searched: int
    above_threshold_count: int


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Normalize rows of a 2D float32 matrix to unit L2 length safely."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


def _l2_normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector to unit L2 length safely."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


class VectorIndex:
    """Exact cosine similarity index backed by NumPy float32 arrays."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]] | np.ndarray,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a VectorIndex with zero chunks.")

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or matrix.shape[1] == 0:
            raise ValueError(
                "Embeddings must be a non-empty 2D matrix matching the number of chunks."
            )

        self._chunks: list[DocumentChunk] = list(chunks)
        self._normalized_matrix: np.ndarray = _l2_normalize_matrix(matrix)

    @property
    def size(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks)

    @property
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""
        return int(self._normalized_matrix.shape[1])

    @property
    def chunks(self) -> list[DocumentChunk]:
        """Return a shallow copy of stored document chunks."""
        return list(self._chunks)

    def search(
        self,
        query_embedding: list[float] | np.ndarray,
        top_k: int = 4,
        min_similarity: float = 0.0,
    ) -> SearchResult:
        """Return top-K chunks ranked by cosine similarity to `query_embedding`."""
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim != 1 or query_vec.shape[0] != self.dimension:
            raise ValueError(
                f"Query embedding dimension ({query_vec.shape}) does not match "
                f"index dimension ({self.dimension})."
            )

        norm_query = _l2_normalize_vector(query_vec)
        scores = self._normalized_matrix @ norm_query
        sorted_indices = np.argsort(scores)[::-1]

        max_score = float(scores[sorted_indices[0]]) if len(sorted_indices) else 0.0
        above_threshold_indices = [
            int(idx) for idx in sorted_indices if float(scores[idx]) >= min_similarity
        ]

        # Return up to top_k matches above threshold; if none meet the threshold,
        # surface top_k diagnostic candidates in `hits` only when min_similarity == 0,
        # otherwise return empty hits while exposing `max_score` and preview helper.
        selected_indices = above_threshold_indices[:top_k]
        hits = [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=float(scores[idx]),
                rank=rank,
            )
            for rank, idx in enumerate(selected_indices, start=1)
        ]

        return SearchResult(
            hits=hits,
            max_score=max_score,
            total_chunks_searched=len(self._chunks),
            above_threshold_count=len(above_threshold_indices),
        )

    def top_candidates(
        self,
        query_embedding: list[float] | np.ndarray,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """Return top-K raw similarity candidates regardless of threshold (for diagnostics)."""
        return self.search(
            query_embedding=query_embedding,
            top_k=top_k,
            min_similarity=-1.0,
        ).hits
