"""Input validation utilities for doczee uploads, chunking, and queries."""

from __future__ import annotations

import re
from pathlib import Path

from src.config import (
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MIN_QUERY_LENGTH,
    MIN_TOP_K,
    SUPPORTED_EXTENSIONS,
)

_ALPHANUMERIC_RE = re.compile(r"[A-Za-z0-9]")


class ValidationError(ValueError):
    """Raised when user input, uploaded files, or pipeline parameters are invalid."""


def validate_query(query: str | None) -> str:
    """Validate and normalize a user's question before embedding or retrieval."""
    if query is None or not isinstance(query, str):
        raise ValidationError("Question must be provided as text.")

    cleaned = query.strip()
    if not cleaned:
        raise ValidationError("Please enter a question before submitting.")

    if not _ALPHANUMERIC_RE.search(cleaned):
        raise ValidationError("Question must contain meaningful letters or numbers.")

    if len(cleaned) < MIN_QUERY_LENGTH:
        raise ValidationError(
            f"Question is too short (minimum {MIN_QUERY_LENGTH} characters, "
            f"got {len(cleaned)})."
        )

    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValidationError(
            f"Question is too long (maximum {MAX_QUERY_LENGTH:,} characters, "
            f"got {len(cleaned):,})."
        )

    return cleaned


def validate_uploaded_file(filename: str | None, data: bytes | None) -> tuple[str, str]:
    """Validate an uploaded document's name, extension, and byte payload.

    Returns `(safe_filename, lowercase_extension)`.
    """
    if not filename or not isinstance(filename, str) or not filename.strip():
        raise ValidationError("Uploaded file is missing a valid filename.")

    safe_name = Path(filename).name.strip()
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValidationError(
            f"Unsupported file type for '{safe_name}'. Supported formats: {allowed}."
        )

    if data is None or not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ValidationError(f"File '{safe_name}' is empty (0 bytes).")

    if len(data) > MAX_FILE_SIZE_BYTES:
        raise ValidationError(
            f"File '{safe_name}' exceeds the {MAX_FILE_SIZE_MB} MB size limit."
        )

    return safe_name, ext


def validate_extracted_text(text: str, filename: str) -> str:
    """Verify that extracted document text contains readable content."""
    cleaned = text.strip()
    if not cleaned or not _ALPHANUMERIC_RE.search(cleaned):
        raise ValidationError(
            f"No readable text could be extracted from '{filename}'. "
            "If this is a scanned/image-only PDF, please run OCR or upload a text-based PDF."
        )
    return cleaned


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    """Validate chunk size and overlap bounds."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValidationError("Chunk size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ValidationError("Chunk overlap must be an integer.")

    if not (MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE):
        raise ValidationError(
            f"Chunk size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} characters."
        )
    if not (MIN_CHUNK_OVERLAP <= chunk_overlap <= MAX_CHUNK_OVERLAP):
        raise ValidationError(
            f"Chunk overlap must be between {MIN_CHUNK_OVERLAP} and {MAX_CHUNK_OVERLAP} characters."
        )
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            "Chunk overlap must be strictly smaller than chunk size so chunks advance forward."
        )
    return chunk_size, chunk_overlap


def validate_retrieval_params(top_k: int, min_similarity: float) -> tuple[int, float]:
    """Validate Top-K and minimum cosine similarity threshold."""
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValidationError("Top-K must be an integer.")
    if not (MIN_TOP_K <= top_k <= MAX_TOP_K):
        raise ValidationError(
            f"Top-K must be between {MIN_TOP_K} and {MAX_TOP_K}."
        )
    if not (0.0 <= float(min_similarity) <= 1.0):
        raise ValidationError("Minimum similarity threshold must be between 0.0 and 1.0.")
    return top_k, float(min_similarity)
