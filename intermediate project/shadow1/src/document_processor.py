"""Document text extraction and sentence-aware overlapping chunking."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.validators import (
    ValidationError,
    validate_chunk_params,
    validate_extracted_text,
    validate_uploaded_file,
)

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class PageSegment:
    """Text extracted from a single logical page (1-indexed for PDFs, 1 for text)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized document extracted from an uploaded text, markdown, or PDF file."""

    doc_id: str
    filename: str
    file_type: str
    pages: tuple[PageSegment, ...]
    full_text: str
    char_count: int
    word_count: int


@dataclass(frozen=True)
class DocumentChunk:
    """A single overlapping chunk prepared for embedding and vector retrieval."""

    chunk_id: str
    doc_id: str
    doc_name: str
    chunk_index: int
    page_numbers: tuple[int, ...]
    text: str
    char_count: int
    word_count: int


def _normalize_text(raw: str) -> str:
    """Clean control characters and excessive whitespace while preserving paragraphs."""
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def _decode_text_bytes(data: bytes, filename: str) -> str:
    """Decode plain text or markdown bytes using UTF-8 with safe fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValidationError(f"Could not decode text file '{filename}' as readable text.")


def _extract_pdf_pages(data: bytes, filename: str) -> list[PageSegment]:
    """Extract per-page text from a PDF payload using `pypdf`."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as exc:
        raise ValidationError(
            f"PDF file '{filename}' appears corrupted or unreadable ({exc})."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(
            f"Failed to open PDF '{filename}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ValidationError(
                f"PDF '{filename}' is password-protected and cannot be read."
            ) from exc
        if decrypt_status == 0:
            raise ValidationError(
                f"PDF '{filename}' is password-protected and cannot be read."
            )

    pages: list[PageSegment] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            raw_page_text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            raw_page_text = ""
        normalized = _normalize_text(raw_page_text)
        if normalized:
            pages.append(PageSegment(page_number=page_idx, text=normalized))
    return pages


def extract_document(
    filename: str,
    data: bytes,
    doc_id: str | None = None,
) -> ExtractedDocument:
    """Validate and extract normalized text and page segments from an uploaded file."""
    safe_name, ext = validate_uploaded_file(filename, data)
    resolved_id = doc_id or safe_name

    if ext == ".pdf":
        pages = _extract_pdf_pages(data, safe_name)
        combined = "\n\n".join(page.text for page in pages)
        validate_extracted_text(combined, safe_name)
    else:
        raw_text = _decode_text_bytes(data, safe_name)
        normalized = _normalize_text(raw_text)
        validate_extracted_text(normalized, safe_name)
        pages = [PageSegment(page_number=1, text=normalized)]
        combined = normalized

    return ExtractedDocument(
        doc_id=resolved_id,
        filename=safe_name,
        file_type=ext.lstrip("."),
        pages=tuple(pages),
        full_text=combined,
        char_count=len(combined),
        word_count=len(combined.split()),
    )


def _split_oversized_unit(unit: str, chunk_size: int) -> list[str]:
    """Split an oversized paragraph into sentences, or words if a single sentence is huge."""
    if len(unit) <= chunk_size:
        return [unit]

    sentences = [s.strip() for s in _SENTENCE_END_RE.split(unit) if s.strip()]
    if len(sentences) > 1:
        pieces: list[str] = []
        current = ""
        for sent in sentences:
            if len(sent) > chunk_size:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(_split_by_words(sent, chunk_size))
            elif not current:
                current = sent
            elif len(current) + 1 + len(sent) <= chunk_size:
                current = f"{current} {sent}"
            else:
                pieces.append(current)
                current = sent
        if current:
            pieces.append(current)
        return pieces

    return _split_by_words(unit, chunk_size)


def _split_by_words(text: str, chunk_size: int) -> list[str]:
    """Hard-split very long text without whitespace/sentence breaks at word boundaries."""
    words = text.split()
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > chunk_size:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), chunk_size):
                pieces.append(word[start : start + chunk_size])
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= chunk_size:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing characters snapped cleanly to a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    first_space = snippet.find(" ")
    if 0 <= first_space < len(snippet) - 1:
        return snippet[first_space + 1 :].strip()
    return snippet.strip()


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split an ExtractedDocument into overlapping chunks preserving page provenance.

    Strategy:
    1. Break each page into paragraph/sentence atomic units bounded by `chunk_size`.
    2. Pack consecutive units into chunks up to `chunk_size` characters.
    3. Seed each new chunk with up to `chunk_overlap` trailing characters from the
       previous chunk so cross-boundary facts stay intact for embedding retrieval.
    """
    valid_size, valid_overlap = validate_chunk_params(chunk_size, chunk_overlap)

    units_with_pages: list[tuple[int, str]] = []
    for page in document.pages:
        paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]
        for para in paragraphs:
            for piece in _split_oversized_unit(para, valid_size):
                units_with_pages.append((page.page_number, piece))

    if not units_with_pages:
        return []

    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_pages: list[int] = []
    current_len = 0

    def _flush_chunk() -> str:
        text = "\n\n".join(current_parts).strip()
        if text:
            idx = len(chunks)
            unique_pages = tuple(sorted(set(current_pages)))
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.doc_id}::chunk_{idx + 1}",
                    doc_id=document.doc_id,
                    doc_name=document.filename,
                    chunk_index=idx,
                    page_numbers=unique_pages,
                    text=text,
                    char_count=len(text),
                    word_count=len(text.split()),
                )
            )
        return text

    for page_num, unit in units_with_pages:
        separator_len = 2 if current_parts else 0
        if current_parts and current_len + separator_len + len(unit) > valid_size:
            flushed_text = _flush_chunk()
            last_page = current_pages[-1]
            overlap_seed = _tail_overlap(flushed_text, valid_overlap)
            # Keep overlap only if it leaves room for the incoming unit.
            if overlap_seed and len(overlap_seed) + 2 + len(unit) <= valid_size:
                current_parts = [overlap_seed, unit]
                current_pages = [last_page, page_num]
                current_len = len(overlap_seed) + 2 + len(unit)
            else:
                current_parts = [unit]
                current_pages = [page_num]
                current_len = len(unit)
        else:
            current_parts.append(unit)
            current_pages.append(page_num)
            current_len += separator_len + len(unit)

    if current_parts:
        _flush_chunk()

    return chunks
