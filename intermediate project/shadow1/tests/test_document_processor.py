"""Tests for text/PDF extraction and overlapping chunking."""

from __future__ import annotations

import pytest

from src.document_processor import chunk_document, extract_document
from src.validators import ValidationError


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a valid minimal multi-page PDF byte stream without external tools."""
    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_nums = [4 + i * 2 for i in range(len(pages))]
    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode("ascii")
    )
    # Object 3: Helvetica font
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(pages):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_num} 0 R >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(body)


def test_extract_document_text_and_markdown() -> None:
    raw = b"Paragraph one about embeddings.\n\n\nParagraph two about retrieval."
    doc = extract_document("notes.md", raw)
    assert doc.filename == "notes.md"
    assert doc.file_type == "md"
    assert len(doc.pages) == 1
    assert "Paragraph one" in doc.full_text
    assert doc.word_count >= 8


def test_extract_document_pdf_preserves_pages() -> None:
    pdf_bytes = _build_minimal_pdf([
        "Page one discusses vector indexing.",
        "Page two explains cosine similarity.",
    ])
    doc = extract_document("rag_guide.pdf", pdf_bytes)
    assert doc.file_type == "pdf"
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert "vector indexing" in doc.pages[0].text
    assert doc.pages[1].page_number == 2
    assert "cosine similarity" in doc.pages[1].text


def test_extract_document_rejects_corrupted_pdf() -> None:
    with pytest.raises(ValidationError, match="corrupted or unreadable"):
        extract_document("broken.pdf", b"not actually a pdf file")


def test_chunk_document_creates_overlapping_chunks() -> None:
    paragraphs = [
        f"Section {i}: " + " ".join(["retrieval"] * 30) + "."
        for i in range(1, 7)
    ]
    doc = extract_document("long.txt", "\n\n".join(paragraphs).encode("utf-8"))
    chunks = chunk_document(doc, chunk_size=450, chunk_overlap=100)

    assert len(chunks) >= 3
    assert all(chunk.char_count <= 450 for chunk in chunks)
    assert all(chunk.doc_name == "long.txt" for chunk in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    # Verify overlap carries tail tokens into the next chunk
    assert any(word in chunks[1].text for word in chunks[0].text.split()[-8:])
