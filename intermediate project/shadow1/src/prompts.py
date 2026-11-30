"""Grounded RAG prompt builders for doczee."""

from __future__ import annotations

from dataclasses import dataclass

from src.vector_store import RetrievedChunk


@dataclass(frozen=True)
class PromptPayload:
    """Pair of system instruction and user prompt passed to Gemini."""

    system_instruction: str
    user_prompt: str


def _format_page_label(pages: tuple[int, ...]) -> str:
    """Format 1-indexed page numbers concisely."""
    if not pages:
        return "n/a"
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}–{pages[-1]}"


def format_context_blocks(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered, metadata-rich source blocks."""
    blocks: list[str] = []
    for item in retrieved_chunks:
        chunk = item.chunk
        page_label = _format_page_label(chunk.page_numbers)
        similarity_pct = f"{max(0.0, item.score) * 100:.1f}%"
        header = (
            f"[S{item.rank}] Source: {chunk.doc_name} | "
            f"Chunk #{chunk.chunk_index + 1} | {page_label} | "
            f"Similarity: {similarity_pct}"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def format_chat_history(history: list[dict[str, str]] | None, max_turns: int = 4) -> str:
    """Serialize recent Q&A turns for conversational continuity without overriding sources."""
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        question = turn.get("question", "").strip()
        answer = turn.get("answer", "").strip()
        if question and answer:
            lines.append(f"User: {question}\nAssistant: {answer}")
    return "\n\n".join(lines)


def build_grounded_qa_prompt(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    chat_history: list[dict[str, str]] | None = None,
) -> PromptPayload:
    """Construct strict document-grounded QA system instructions and prompt."""
    system_instruction = (
        "You are doczee, a strictly grounded document question-answering assistant. "
        "Your ONLY source of truth is the 'Retrieved Document Context' provided below.\n"
        "Rules you must follow:\n"
        "1. Answer ONLY using facts explicitly stated in the retrieved excerpts.\n"
        "2. Do NOT use outside world knowledge, assumptions, or unstated extrapolations.\n"
        "3. Cite supporting excerpts inline using their source tags like [S1] or [S2].\n"
        "4. If the retrieved context does not contain enough information to answer "
        "the question, clearly state: 'I could not find enough evidence in the uploaded "
        "documents to answer that.' and briefly explain what is missing.\n"
        "5. Keep the answer clear, structured, and concise."
    )

    context_section = format_context_blocks(retrieved_chunks)
    history_text = format_chat_history(chat_history)
    history_block = (
        f"Recent Conversation (for pronoun resolution only — still verify facts against context):\n"
        f"{history_text}\n\n"
        if history_text
        else ""
    )

    user_prompt = (
        f"{history_block}"
        f"Retrieved Document Context:\n"
        f"\"\"\"\n{context_section}\n\"\"\"\n\n"
        f"User Question:\n{query}\n\n"
        f"Provide a well-structured Markdown answer grounded strictly in the context above, "
        f"with inline source citations ([S1], [S2], ...)."
    )
    return PromptPayload(system_instruction=system_instruction, user_prompt=user_prompt)
