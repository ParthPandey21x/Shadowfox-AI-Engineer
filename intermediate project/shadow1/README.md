# doczee — Grounded Document Q&A Assistant

**doczee** is an intermediate-level **Retrieval-Augmented Generation (RAG)** application built with **Python**, **Streamlit**, **NumPy**, **pypdf**, and the official **Google GenAI SDK (`google-genai`)**. Upload one or more `.pdf`, `.txt`, or `.md` documents, embed them into a semantic vector index, and ask questions answered strictly from your uploaded content with inline citations and expandable source excerpts.

---

## Key Capabilities

1. **Multi-Document Upload & Text Extraction (`src/document_processor.py`)**
   - Supports uploading multiple `.pdf`, `.txt`, and `.md` files simultaneously (up to 20 MB each).
   - Extracts PDF text page-by-page via `pypdf` with 1-indexed page provenance, while catching corrupted, encrypted, or image-only/scanned PDFs cleanly.
2. **Sentence-Aware Overlapping Chunking (`chunk_document`)**
   - Splits documents on paragraph, sentence, and word boundaries using configurable `chunk_size` (default **900 chars**) and `chunk_overlap` (default **150 chars**).
   - Preserves cross-boundary facts so semantic context is not severed between adjacent sections.
3. **Asymmetric Gemini Embeddings (`src/gemini_client.py`)**
   - Batches document chunks with `gemini-embedding-2` (with automatic fallback to `gemini-embedding-001`) using `task_type="RETRIEVAL_DOCUMENT"` and embeds user questions with `task_type="RETRIEVAL_QUERY"`.
4. **Cosine Similarity Vector Search (`src/vector_store.py`)**
   - L2-normalizes embedding vectors in `numpy.float32` and performs exact cosine similarity ranking (`matrix @ query_vec`) with configurable **Top-K** and **Minimum Similarity Threshold** gating.
5. **Strictly Grounded Q&A & Hallucination Control (`src/prompts.py`, `src/services.py`)**
   - Injects only chunks passing the similarity threshold into the prompt as `[S1]`, `[S2]`, ... context blocks.
   - Instructs Gemini to answer exclusively from retrieved excerpts, cite sources inline, and refuse to guess from parametric memory when evidence is absent.
6. **API Key Studio & Modernized UI (`app.py`, `src/ui_components.py`)**
   - Dedicated **API Key Room** (inline banner + sidebar studio) supporting session-only keys, optional saving to `.env`, and live key verification.
   - Three workspace views: **Ask doczee**, **Document & Chunk Explorer**, and **RAG Pipeline & Chunking**.
   - Includes a built-in **Sample Knowledge Base** for immediate testing.

---

## Project Structure

```text
shadow1/
├── app.py                        # Streamlit entry point & multi-tab doczee UI
├── src/
│   ├── __init__.py
│   ├── config.py                 # Runtime config, model lists, & .env key helpers
│   ├── validators.py             # File, query, chunking, & threshold validation
│   ├── document_processor.py     # PDF/TXT/MD extraction & overlapping chunker
│   ├── gemini_client.py          # Google GenAI SDK wrapper (generation + embeddings)
│   ├── vector_store.py           # NumPy L2-normalized cosine similarity index
│   ├── prompts.py                # Strict RAG grounding & citation prompts
│   ├── services.py               # Document ingestion & retrieval QA orchestration
│   └── ui_components.py          # Modernized CSS, hero, KPI cards, & source cards
├── tests/
│   ├── test_config.py
│   ├── test_validators.py
│   ├── test_document_processor.py
│   ├── test_vector_store.py
│   ├── test_gemini_client.py
│   ├── test_prompts.py
│   ├── test_services.py
│   └── test_app.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Running

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Your Gemini API Key

You can either:
- Paste your key directly inside **doczee's API Key Studio** in the web UI (session-only or click **Save to .env**), **or**
- Copy `.env.example` to `.env` and set `GEMINI_API_KEY`:

```env
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

### 3. Launch doczee

#### Option A: Run inside VS Code (Recommended)
1. Open the `shadow1` folder in VS Code (**File → Open Folder...**).
2. Press **`F5`** (or open **Run and Debug** and click **Run doczee (Streamlit)** via `.vscode/launch.json`), **or** press **`Ctrl+Shift+B`** to run the default VS Code task (`.vscode/tasks.json`).
3. Or open the VS Code Terminal (**`Ctrl+` `**), and run:
   ```bash
   python -m streamlit run app.py
   ```
4. Open `http://localhost:8501` in your browser.

#### Option B: Run from any terminal
```bash
streamlit run app.py
```

### 4. Run Automated Tests

```bash
python -m pytest -v
```
