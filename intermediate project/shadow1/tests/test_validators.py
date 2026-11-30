"""Unit tests for doczee input and upload validators."""

from __future__ import annotations

import pytest

from src.validators import (
    ValidationError,
    validate_chunk_params,
    validate_extracted_text,
    validate_query,
    validate_retrieval_params,
    validate_uploaded_file,
)


@pytest.mark.parametrize(
    "bad_query",
    [None, "", "   ", "??!!...", "hi"],
)
def test_validate_query_rejects_invalid(bad_query) -> None:
    with pytest.raises(ValidationError):
        validate_query(bad_query)


def test_validate_query_accepts_and_strips_valid_question() -> None:
    assert validate_query("  What is the warranty period?  ") == "What is the warranty period?"


def test_validate_uploaded_file_rejects_unsupported_and_empty() -> None:
    with pytest.raises(ValidationError, match="Unsupported file type"):
        validate_uploaded_file("spreadsheet.xlsx", b"abc")

    with pytest.raises(ValidationError, match="empty"):
        validate_uploaded_file("notes.txt", b"")


def test_validate_uploaded_file_accepts_pdf_txt_md() -> None:
    assert validate_uploaded_file("folder/guide.PDF", b"%PDF-1.4 data") == ("guide.PDF", ".pdf")
    assert validate_uploaded_file("readme.md", b"# Heading") == ("readme.md", ".md")
    assert validate_uploaded_file("notes.txt", b"Hello") == ("notes.txt", ".txt")


def test_validate_extracted_text_rejects_blank() -> None:
    with pytest.raises(ValidationError, match="No readable text"):
        validate_extracted_text("   \n\n  ", "scan.pdf")


def test_validate_chunk_params_bounds() -> None:
    assert validate_chunk_params(900, 150) == (900, 150)
    with pytest.raises(ValidationError, match="strictly smaller"):
        validate_chunk_params(400, 400)
    with pytest.raises(ValidationError, match="Chunk size"):
        validate_chunk_params(100, 20)


def test_validate_retrieval_params_bounds() -> None:
    assert validate_retrieval_params(4, 0.25) == (4, 0.25)
    with pytest.raises(ValidationError, match="Top-K"):
        validate_retrieval_params(0, 0.2)
    with pytest.raises(ValidationError, match="similarity"):
        validate_retrieval_params(4, 1.5)
