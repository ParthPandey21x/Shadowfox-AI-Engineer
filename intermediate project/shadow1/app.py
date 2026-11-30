"""Streamlit entry point for doczee — Grounded Document Q&A Assistant."""

from __future__ import annotations

import streamlit as st

from src.config import (
    AVAILABLE_CHAT_MODELS,
    AVAILABLE_EMBEDDING_MODELS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_TOP_K,
    MIN_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MIN_TOP_K,
    PLACEHOLDER_API_KEYS,
    AppConfig,
    load_config,
    save_api_key_to_env,
)
from src.gemini_client import GeminiClient, GeminiServiceError
from src.services import IndexedCorpus, QAResult, answer_question, ingest_documents
from src.ui_components import (
    inject_custom_styles,
    qa_history_to_markdown,
    render_chunk_card,
    render_document_summary,
    render_masthead,
    render_qa_turn,
    render_sidebar_doc_list,
    run_with_feedback,
)

_SAMPLE_DOCS: list[tuple[str, bytes]] = [
    (
        "solar_microgrid_handbook.txt",
        (
            "Solar Microgrid Architecture & Operations Handbook\n\n"
            "1. System Overview\n"
            "A community solar microgrid pairs photovoltaic (PV) arrays with lithium iron "
            "phosphate (LFP) battery storage and grid-forming inverters to deliver resilient "
            "power to 120 to 450 households. During normal grid-tied operation, the microgrid "
            "exports surplus midday generation to the utility feeder. When a grid outage "
            "occurs, the static transfer switch isolates the microgrid within 16 milliseconds "
            "so critical loads such as clinics and water pumps remain uninterrupted.\n\n"
            "2. Sizing & Autonomy Targets\n"
            "Standard site design allocates 3.5 kW of solar PV per household and 8.0 kWh "
            "of usable LFP battery capacity per household. This provides 18 hours of full-load "
            "autonomy or 42 hours of critical-load-only autonomy under overcast conditions. "
            "LFP cells are preferred over NMC chemistries because LFP offers 4,000+ charge "
            "cycles at 80% depth of discharge and superior thermal stability.\n\n"
            "3. Preventive Maintenance Schedule\n"
            "Operators perform quarterly infrared thermography inspections on combiner boxes, "
            "semi-annual torque checks on DC busbars, and annual firmware audits on inverter "
            "controllers. Panel washing is scheduled every 60 days in dry dusty climates to "
            "prevent soiling losses exceeding 9%."
        ).encode("utf-8"),
    ),
    (
        "doczee_rag_notes.md",
        (
            "# Grounded Retrieval Notes\n\n"
            "## Chunking Rationale\n"
            "Large PDFs and technical manuals lose retrieval precision if embedded as one "
            "block. Splitting text into 900-character chunks with a 150-character overlap "
            "keeps complete ideas together while preserving facts across paragraph breaks.\n\n"
            "## Similarity Gating\n"
            "Before generating an answer, doczee computes cosine similarity between the "
            "normalized query embedding and every indexed chunk vector. If no chunk passes "
            "the similarity threshold, doczee declines to guess from model memory."
        ).encode("utf-8"),
    ),
]


def _get_runtime_config() -> AppConfig:
    """Resolve active configuration combining `.env` and session overrides."""
    return load_config(
        override_api_key=st.session_state.get("ui_api_key") or None,
        override_model=st.session_state.get("ui_chat_model") or None,
        override_embedding_model=st.session_state.get("ui_embed_model") or None,
    )


def _apply_api_key(raw_key: str, persist_to_env: bool = False) -> None:
    """Validate and apply an API key entered in the UI."""
    cleaned = raw_key.strip()
    if not cleaned:
        st.warning("Enter a Gemini API key first.")
        return
    if cleaned.lower() in PLACEHOLDER_API_KEYS:
        st.warning("Replace the placeholder with your actual Google AI Studio key.")
        return

    st.session_state["ui_api_key"] = cleaned
    if persist_to_env:
        try:
            save_api_key_to_env(cleaned)
            st.success("API key saved to .env and activated.")
        except OSError as exc:
            st.warning(f"Key activated for this session (could not write .env: {exc}).")
    else:
        st.success("API key activated for this session.")


def _render_sidebar(config: AppConfig, corpus: IndexedCorpus | None) -> None:
    """Render a calm sidebar focused on documents, with settings tucked away."""
    with st.sidebar:
        st.subheader("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or Markdown",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="doczee_file_uploader",
            label_visibility="collapsed",
        )

        chunk_size = st.session_state.get("cfg_chunk_size", DEFAULT_CHUNK_SIZE)
        chunk_overlap = st.session_state.get("cfg_chunk_overlap", DEFAULT_CHUNK_OVERLAP)

        if st.button(
            "Index Documents",
            type="primary",
            use_container_width=True,
            key="btn_index_docs",
        ):
            payloads = [(f.name, f.getvalue()) for f in (uploaded_files or [])]
            new_corpus = run_with_feedback(
                "Reading files, chunking, and building vector index...",
                lambda: ingest_documents(
                    files=payloads,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    client=GeminiClient(config=config),
                ),
            )
            if new_corpus is not None:
                st.session_state["doczee_corpus"] = new_corpus
                st.session_state["doczee_qa_history"] = []
                st.rerun()

        if st.button(
            "Load Sample Documents",
            use_container_width=True,
            key="btn_load_sample_docs",
        ):
            new_corpus = run_with_feedback(
                "Indexing sample documents...",
                lambda: ingest_documents(
                    files=_SAMPLE_DOCS,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    client=GeminiClient(config=config),
                ),
            )
            if new_corpus is not None:
                st.session_state["doczee_corpus"] = new_corpus
                st.session_state["doczee_qa_history"] = []
                st.rerun()

        if corpus is not None:
            st.caption("Indexed")
            render_sidebar_doc_list(corpus)
            if st.button("Clear documents", use_container_width=True, key="btn_reset_kb"):
                st.session_state.pop("doczee_corpus", None)
                st.session_state.pop("doczee_qa_history", None)
                st.rerun()

        st.divider()

        # Quiet collapsible drawer for API key & retrieval parameters
        with st.expander("API Key & Retrieval Settings", expanded=not config.has_api_key):
            st.caption(
                f"API Key: `{config.masked_key}`"
                if config.has_api_key
                else "No Gemini API key configured"
            )
            key_input = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Paste your AIza... key",
                key="sidebar_api_key_input",
            )
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Use Key", use_container_width=True, key="btn_apply_key"):
                    _apply_api_key(key_input, persist_to_env=False)
                    st.rerun()
            with col_b:
                if st.button("Save to .env", use_container_width=True, key="btn_save_key"):
                    _apply_api_key(key_input, persist_to_env=True)
                    st.rerun()

            col_test, col_clear = st.columns(2)
            with col_test:
                if st.button("Test Key", use_container_width=True, key="btn_verify_key"):
                    active_cfg = _get_runtime_config()
                    try:
                        with st.spinner("Checking..."):
                            dim = GeminiClient(config=active_cfg).verify_connection()
                        st.success(f"Connected ({dim}-d)")
                    except GeminiServiceError as exc:
                        st.error(str(exc))
            with col_clear:
                if st.button("Reset Key", use_container_width=True, key="btn_clear_key"):
                    st.session_state.pop("ui_api_key", None)
                    st.rerun()

            st.divider()
            current_chat = config.model_name
            chat_options = list(AVAILABLE_CHAT_MODELS)
            if current_chat not in chat_options:
                chat_options.insert(0, current_chat)
            st.selectbox(
                "Chat Model",
                options=chat_options,
                index=chat_options.index(current_chat),
                key="ui_chat_model",
            )

            current_embed = config.embedding_model
            embed_options = list(AVAILABLE_EMBEDDING_MODELS)
            if current_embed not in embed_options:
                embed_options.insert(0, current_embed)
            st.selectbox(
                "Embedding Model",
                options=embed_options,
                index=embed_options.index(current_embed),
                key="ui_embed_model",
            )

            c_size = st.slider(
                "Chunk size (chars)",
                min_value=MIN_CHUNK_SIZE,
                max_value=MAX_CHUNK_SIZE,
                value=DEFAULT_CHUNK_SIZE,
                step=50,
                key="cfg_chunk_size",
            )
            max_ov = min(MAX_CHUNK_OVERLAP, c_size - 50)
            st.slider(
                "Chunk overlap (chars)",
                min_value=MIN_CHUNK_OVERLAP,
                max_value=max_ov,
                value=min(DEFAULT_CHUNK_OVERLAP, max_ov),
                step=25,
                key="cfg_chunk_overlap",
            )
            st.slider(
                "Top-K retrieved passages",
                min_value=MIN_TOP_K,
                max_value=MAX_TOP_K,
                value=DEFAULT_TOP_K,
                key="cfg_top_k",
            )
            st.slider(
                "Minimum similarity",
                min_value=0.0,
                max_value=0.80,
                value=DEFAULT_MIN_SIMILARITY,
                step=0.05,
                key="cfg_min_similarity",
            )


def _render_missing_key_room(config: AppConfig) -> None:
    """Show a clean, unobtrusive API key setup box only when no key is active."""
    if config.has_api_key:
        return

    st.markdown(
        """
        <div class="dz-note-box">
            <div class="dz-note-title">Add your Gemini API key to begin</div>
            <div class="dz-note-desc">
                Paste a Google AI Studio key below to generate embeddings and grounded answers.
                You can apply it for this session only or save it to your local <code>.env</code> file.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_in, col_b1, col_b2 = st.columns([3, 1, 1])
    with col_in:
        inline_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your GEMINI_API_KEY",
            label_visibility="collapsed",
            key="inline_api_key_input",
        )
    with col_b1:
        if st.button("Use Key", type="primary", use_container_width=True, key="btn_inline_apply"):
            _apply_api_key(inline_key, persist_to_env=False)
            st.rerun()
    with col_b2:
        if st.button("Save to .env", use_container_width=True, key="btn_inline_save"):
            _apply_api_key(inline_key, persist_to_env=True)
            st.rerun()


def _submit_question(query_text: str, config: AppConfig, corpus: IndexedCorpus | None) -> None:
    """Run vector search and generate a strictly document-grounded answer."""
    top_k = st.session_state.get("cfg_top_k", DEFAULT_TOP_K)
    min_sim = st.session_state.get("cfg_min_similarity", DEFAULT_MIN_SIMILARITY)
    prior_turns: list[QAResult] = st.session_state.get("doczee_qa_history", [])
    chat_history = [
        {"question": turn.query, "answer": turn.answer}
        for turn in prior_turns[-4:]
    ]

    result = run_with_feedback(
        "Searching documents and drafting grounded answer...",
        lambda: answer_question(
            query=query_text,
            corpus=corpus,
            top_k=top_k,
            min_similarity=min_sim,
            chat_history=chat_history,
            client=GeminiClient(config=config),
        ),
    )
    if result is not None:
        prior_turns.append(result)
        st.session_state["doczee_qa_history"] = prior_turns


def _render_ask_tab(config: AppConfig, corpus: IndexedCorpus | None) -> None:
    """Render the clean Q&A canvas."""
    if corpus is None:
        st.markdown(
            """
            <div class="dz-note-box">
                <div class="dz-note-title">No documents indexed yet</div>
                <div class="dz-note-desc">
                    Upload one or more <code>.pdf</code>, <code>.txt</code>, or <code>.md</code> files
                    in the left panel and click <strong>Index Documents</strong> — or click
                    <strong>Load Sample Documents</strong> to try doczee right away.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.form("doczee_qa_form", clear_on_submit=False):
        query_input = st.text_input(
            "Ask a question about your uploaded documents",
            placeholder="Ask anything covered in your documents...",
            key="doczee_query_input",
            label_visibility="collapsed",
        )
        col_ask, col_clear = st.columns([4, 1])
        with col_ask:
            ask_clicked = st.form_submit_button(
                "Ask doczee", type="primary", use_container_width=True
            )
        with col_clear:
            clear_clicked = st.form_submit_button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state["doczee_qa_history"] = []
        st.rerun()

    if ask_clicked:
        _submit_question(query_input, config, corpus)

    history: list[QAResult] = st.session_state.get("doczee_qa_history", [])

    # Show subtle starter suggestions only before the first question on sample docs
    doc_names = {d.filename for d in corpus.documents}
    if not history and "solar_microgrid_handbook.txt" in doc_names:
        st.caption("Suggested questions:")
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                "How fast does the static transfer switch isolate an outage?",
                key="sample_q_btn_0",
                use_container_width=True,
            ):
                _submit_question(
                    "How fast does the static transfer switch isolate an outage?",
                    config,
                    corpus,
                )
        with c2:
            if st.button(
                "Why are LFP batteries chosen over NMC?",
                key="sample_q_btn_1",
                use_container_width=True,
            ):
                _submit_question(
                    "Why are LFP batteries chosen over NMC?",
                    config,
                    corpus,
                )

    if history:
        for idx, turn in enumerate(reversed(history)):
            render_qa_turn(turn, expanded_sources=(idx == 0))

        st.write("")
        st.download_button(
            label="Export Q&A (.md)",
            data=qa_history_to_markdown(history),
            file_name="doczee_qa_notes.md",
            mime="text/markdown",
            key="btn_download_transcript",
        )


def _render_chunks_tab(corpus: IndexedCorpus | None) -> None:
    """Render document summaries and chunk inspection."""
    if corpus is None:
        st.info("Index at least one document to inspect extracted text and chunks.")
        return

    counts_by_doc: dict[str, int] = {}
    for chunk in corpus.chunks:
        counts_by_doc[chunk.doc_id] = counts_by_doc.get(chunk.doc_id, 0) + 1

    st.subheader("Uploaded Documents")
    for doc in corpus.documents:
        render_document_summary(doc, counts_by_doc.get(doc.doc_id, 0))

    st.write("")
    st.subheader("Document Chunks")
    col_doc, col_search = st.columns([1, 2])
    with col_doc:
        doc_options = ["All Documents"] + [doc.filename for doc in corpus.documents]
        selected_doc = st.selectbox("Document", doc_options, key="explorer_doc_filter")
    with col_search:
        keyword_filter = st.text_input(
            "Filter text",
            placeholder="Search inside chunks...",
            key="explorer_keyword_filter",
        ).strip().lower()

    filtered = [
        chunk
        for chunk in corpus.chunks
        if (selected_doc == "All Documents" or chunk.doc_name == selected_doc)
        and (not keyword_filter or keyword_filter in chunk.text.lower())
    ]

    st.caption(
        f"{len(filtered)} of {corpus.total_chunks} chunks · "
        f"{corpus.chunk_size} char target · {corpus.chunk_overlap} char overlap"
    )

    for chunk in filtered[:50]:
        render_chunk_card(chunk)

    if len(filtered) > 50:
        st.caption(f"Showing first 50 of {len(filtered)} matching chunks.")


def _render_how_it_works_tab(config: AppConfig, corpus: IndexedCorpus | None) -> None:
    """Explain the practical RAG design decisions clearly and concisely."""
    active_size = corpus.chunk_size if corpus else st.session_state.get("cfg_chunk_size", DEFAULT_CHUNK_SIZE)
    active_overlap = corpus.chunk_overlap if corpus else st.session_state.get("cfg_chunk_overlap", DEFAULT_CHUNK_OVERLAP)
    active_embed = corpus.embedding_model if corpus else config.embedding_model

    st.markdown(
        f"""
        ### Document Ingestion & Extraction
        Uploaded `.pdf` files are parsed page-by-page using `pypdf` so each passage keeps its
        source filename and page number. Plain text and Markdown files are decoded safely with
        UTF-8 fallbacks, normalized to remove irregular whitespace, and validated before any API
        call is made (catching empty uploads, unsupported types, corrupted files, and scanned
        image-only PDFs).

        ### Chunk Size Selection & Overlap
        Long documents are split into **{active_size}-character** chunks with a
        **{active_overlap}-character** overlap (`src/document_processor.py`).
        - **Why {active_size} characters:** Roughly 140–180 words keeps a complete paragraph or
          technical definition intact while staying focused enough that its embedding vector
          does not dilute across unrelated topics.
        - **Why {active_overlap} characters of overlap:** Snapping trailing words from one chunk
          into the start of the next prevents answers split across paragraph boundaries from
          dropping out of retrieval.
        - Splits respect paragraph breaks (`\\n\\n`) and sentence endings (`. `, `? `, `! `)
          before falling back to word boundaries.

        ### Embeddings & Vector Similarity Retrieval
        Each chunk is embedded in batches using `{active_embed}` (`task_type="RETRIEVAL_DOCUMENT"`),
        and user questions are embedded separately with `task_type="RETRIEVAL_QUERY"`. Vectors
        are L2-normalized in a `numpy.float32` matrix (`src/vector_store.py`), and queries rank
        all chunks by exact cosine similarity.

        ### Grounding & Hallucination Prevention
        Only chunks passing the minimum similarity threshold are injected into the prompt as
        numbered context blocks (`[S1]`, `[S2]`, ...). The prompt (`src/prompts.py`) instructs
        the model at low temperature (`0.2`) to answer exclusively from those excerpts, cite
        them inline, and explicitly state when the uploaded documents lack sufficient evidence
        instead of falling back to model memory.
        """
    )


def main() -> None:
    """Configure page layout and render doczee."""
    st.set_page_config(
        page_title="doczee",
        page_icon="📘",
        layout="wide",
    )
    inject_custom_styles()

    config = _get_runtime_config()
    corpus: IndexedCorpus | None = st.session_state.get("doczee_corpus")

    _render_sidebar(config, corpus)

    # Refresh after sidebar interactions
    config = _get_runtime_config()
    corpus = st.session_state.get("doczee_corpus")

    render_masthead(config, corpus)
    _render_missing_key_room(config)

    tab_ask, tab_chunks, tab_guide = st.tabs(
        ["Ask", "Chunks & Sources", "How It Works"]
    )

    with tab_ask:
        _render_ask_tab(config, corpus)
    with tab_chunks:
        _render_chunks_tab(corpus)
    with tab_guide:
        _render_how_it_works_tab(config, corpus)


if __name__ == "__main__":
    main()
