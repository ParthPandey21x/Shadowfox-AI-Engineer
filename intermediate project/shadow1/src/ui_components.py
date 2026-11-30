"""Clean, editorial UI components and styling for doczee."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import TypeVar

import streamlit as st

from src.config import APP_NAME, AppConfig
from src.document_processor import DocumentChunk, ExtractedDocument
from src.gemini_client import GeminiServiceError
from src.services import IndexedCorpus, QAResult
from src.validators import ValidationError
from src.vector_store import RetrievedChunk

T = TypeVar("T")

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Newsreader:opsz,wght@6..72,500;6..72,600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

.block-container {
    max-width: 920px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Top editorial masthead */
.dz-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.22);
}

.dz-wordmark-wrap {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
}

.dz-wordmark {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.15rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1;
    margin: 0;
}

.dz-tagline {
    font-size: 0.9rem;
    opacity: 0.65;
    margin: 0;
}

.dz-status {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.8rem;
    opacity: 0.78;
}

.dz-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    background: #9ca3af;
}

.dz-dot.ok {
    background: #16a34a;
}

.dz-dot.warn {
    background: #d97706;
}

/* Calm empty / setup surface */
.dz-note-box {
    padding: 1.15rem 1.3rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.24);
    background: rgba(128, 128, 128, 0.035);
    margin-bottom: 1.25rem;
}

.dz-note-title {
    font-weight: 600;
    font-size: 0.98rem;
    margin-bottom: 0.25rem;
}

.dz-note-desc {
    font-size: 0.88rem;
    opacity: 0.78;
    line-height: 1.5;
}

/* Q&A turn */
.dz-turn {
    margin-top: 1.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid rgba(128, 128, 128, 0.16);
}

.dz-question {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.28rem;
    font-weight: 500;
    line-height: 1.35;
    margin-bottom: 0.5rem;
}

.dz-grounding-line {
    font-size: 0.78rem;
    opacity: 0.68;
    margin-bottom: 0.75rem;
}

.dz-grounding-line .ok {
    color: #16a34a;
    font-weight: 600;
}

.dz-grounding-line .low {
    color: #d97706;
    font-weight: 600;
}

.dz-answer-body {
    font-size: 0.96rem;
    line-height: 1.65;
}

/* Retrieved source passage */
.dz-source {
    padding: 0.85rem 1rem;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    border-left: 3px solid rgba(128, 128, 128, 0.55);
    background: rgba(128, 128, 128, 0.03);
    margin-bottom: 0.65rem;
}

.dz-source-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.8rem;
    margin-bottom: 0.45rem;
}

.dz-cite-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    padding: 0.1rem 0.42rem;
    border-radius: 4px;
    border: 1px solid rgba(128, 128, 128, 0.3);
    margin-right: 0.45rem;
}

.dz-source-meta {
    opacity: 0.7;
}

.dz-source-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    opacity: 0.75;
}

.dz-source-text {
    font-size: 0.86rem;
    line-height: 1.55;
    white-space: pre-wrap;
    opacity: 0.9;
}

/* Sidebar document list */
.dz-doc-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    padding: 0.4rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    font-size: 0.83rem;
}

.dz-doc-name {
    font-weight: 500;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.dz-doc-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    opacity: 0.65;
    flex-shrink: 0;
}

/* Explorer chunk row */
.dz-chunk-row {
    padding: 0.85rem 1rem;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.2);
    margin-bottom: 0.6rem;
}

/* Subtle Streamlit button & tab polish */
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.9rem;
    font-weight: 500;
}

/* Hide Streamlit footer & deploy clutter if present */
footer {visibility: hidden;}
</style>
"""


def inject_custom_styles() -> None:
    """Inject clean editorial CSS."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_masthead(config: AppConfig, corpus: IndexedCorpus | None) -> None:
    """Render a quiet, uncluttered editorial header."""
    if not config.has_api_key:
        dot_cls = "warn"
        status_text = "API key needed"
    elif corpus is None:
        dot_cls = ""
        status_text = "No documents indexed"
    else:
        dot_cls = "ok"
        doc_word = "document" if corpus.total_documents == 1 else "documents"
        status_text = f"{corpus.total_documents} {doc_word} · {corpus.total_chunks} chunks"

    st.markdown(
        f"""
        <div class="dz-header">
            <div class="dz-wordmark-wrap">
                <h1 class="dz-wordmark">{APP_NAME}</h1>
                <p class="dz-tagline">Ask questions grounded in your documents</p>
            </div>
            <div class="dz-status">
                <span class="dz-dot {dot_cls}"></span>
                <span>{html.escape(status_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_with_feedback(spinner_text: str, action: Callable[[], T]) -> T | None:
    """Execute a service call with spinner and clean validation/API error feedback."""
    try:
        with st.spinner(spinner_text):
            return action()
    except ValidationError as exc:
        st.warning(str(exc))
    except GeminiServiceError as exc:
        st.error(str(exc))
    return None


def _format_pages(pages: tuple[int, ...]) -> str:
    if not pages:
        return ""
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}–{pages[-1]}"


def render_source_list(chunks: list[RetrievedChunk]) -> None:
    """Render retrieved supporting passages cleanly."""
    for item in chunks:
        chunk = item.chunk
        sim_pct = max(0.0, min(1.0, item.score)) * 100.0
        page_str = _format_pages(chunk.page_numbers)
        meta_parts = [f"Chunk {chunk.chunk_index + 1}"]
        if page_str:
            meta_parts.insert(0, page_str)
        meta_text = " · ".join(meta_parts)

        st.markdown(
            f"""
            <div class="dz-source">
                <div class="dz-source-top">
                    <div>
                        <span class="dz-cite-tag">S{item.rank}</span>
                        <strong>{html.escape(chunk.doc_name)}</strong>
                        <span class="dz-source-meta"> · {html.escape(meta_text)}</span>
                    </div>
                    <span class="dz-source-score">{sim_pct:.0f}% match</span>
                </div>
                <div class="dz-source-text">{html.escape(chunk.text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_qa_turn(turn: QAResult, expanded_sources: bool = True) -> None:
    """Render a question, grounded answer, and its supporting source context."""
    status_html = (
        f'<span class="ok">Grounded in {len(turn.retrieved_chunks)} source(s)</span> '
        f'· top match {max(0.0, turn.top_similarity):.0%}'
        if turn.grounded
        else f'<span class="low">Insufficient document match</span> '
        f'· top match {max(0.0, turn.top_similarity):.0%}'
    )

    st.markdown(
        f"""
        <div class="dz-turn">
            <div class="dz-question">{html.escape(turn.query)}</div>
            <div class="dz-grounding-line">{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(turn.answer)

    if turn.retrieved_chunks:
        with st.expander(
            f"Sources ({len(turn.retrieved_chunks)})",
            expanded=expanded_sources,
        ):
            render_source_list(turn.retrieved_chunks)
    elif turn.diagnostic_candidates:
        with st.expander(
            "Closest passages (below similarity threshold)",
            expanded=False,
        ):
            render_source_list(turn.diagnostic_candidates)


def render_sidebar_doc_list(corpus: IndexedCorpus) -> None:
    """Render a clean compact list of indexed documents inside the sidebar."""
    counts: dict[str, int] = {}
    for chunk in corpus.chunks:
        counts[chunk.doc_id] = counts.get(chunk.doc_id, 0) + 1

    rows = []
    for doc in corpus.documents:
        c_count = counts.get(doc.doc_id, 0)
        rows.append(
            f'<div class="dz-doc-row">'
            f'<span class="dz-doc-name" title="{html.escape(doc.filename)}">{html.escape(doc.filename)}</span>'
            f'<span class="dz-doc-meta">{len(doc.pages)}p · {c_count}c</span>'
            f"</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_document_summary(doc: ExtractedDocument, chunk_count: int) -> None:
    """Render a clean document overview row in the Chunks & Sources tab."""
    st.markdown(
        f"""
        <div class="dz-doc-row" style="padding: 0.65rem 0;">
            <div>
                <span class="dz-cite-tag">{html.escape(doc.file_type.upper())}</span>
                <strong>{html.escape(doc.filename)}</strong>
            </div>
            <span class="dz-doc-meta">
                {len(doc.pages)} page(s) · {doc.word_count:,} words · {chunk_count} chunk(s)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chunk_card(chunk: DocumentChunk) -> None:
    """Render a clean chunk row in the Chunks & Sources tab."""
    page_str = _format_pages(chunk.page_numbers)
    meta = f"{page_str} · " if page_str else ""
    st.markdown(
        f"""
        <div class="dz-chunk-row">
            <div class="dz-source-top">
                <div>
                    <span class="dz-cite-tag">#{chunk.chunk_index + 1}</span>
                    <strong>{html.escape(chunk.doc_name)}</strong>
                    <span class="dz-source-meta"> · {html.escape(meta)}{chunk.char_count} chars</span>
                </div>
                <span class="dz-source-score">{chunk.word_count} words</span>
            </div>
            <div class="dz-source-text">{html.escape(chunk.text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def qa_history_to_markdown(history: list[QAResult]) -> str:
    """Export Q&A turns and cited excerpts into clean Markdown."""
    lines = ["# doczee Q&A Notes", ""]
    for idx, turn in enumerate(history, start=1):
        lines.append(f"## {idx}. {turn.query}")
        lines.append("")
        lines.append(turn.answer)
        if turn.retrieved_chunks:
            lines.append("")
            lines.append("**Sources:**")
            for src in turn.retrieved_chunks:
                lines.append(
                    f"- `[S{src.rank}]` **{src.chunk.doc_name}** "
                    f"(Chunk {src.chunk.chunk_index + 1}, {src.score:.0%} match): "
                    f"{src.chunk.text[:220].replace(chr(10), ' ')}..."
                )
        lines.append("\n---\n")
    return "\n".join(lines)
