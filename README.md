# StudyForge AI — Student Study Utility App

StudyForge AI is a beginner-friendly, dark-themed AI student utility application built with Python (standard library only) and vanilla HTML/CSS/JavaScript. Rather than acting as an unstructured generic chatbot, it guides students through four focused academic workflows using structured prompts, client + server input validation, and clear API error handling.

## Key Features

- **4 Dedicated Student Study Modes**:
  1. **Summarize Notes**: Converts lecture notes into structured study sheets (`Detailed Study Sheet`, `Quick Bullet Brief`, or `Cornell-Style Notes`).
  2. **Quiz Generator**: Generates interactive multiple-choice and short-answer practice quizzes with instant grading, answer reveal, and explanations.
  3. **Answer Improver**: Evaluates a student's draft answer (optionally paired with the exam/assignment question), highlights gaps, and provides an upgraded rewrite.
  4. **Concept Explainer**: Breaks down difficult topics using plain-English overviews, real-world analogies, step-by-step explanations, worked examples, and common pitfalls.
- **Bring Your Own Gemini API Key + Full Latest Model Lineup**:
  - Uses `GEMINI_API_KEY` from `.env` automatically (or paste a key in the top bar) with full access to Gemini models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, `gemini-4-carbon`, `gemma-4-31b-it`, and more).
  - Supports **Custom Model IDs**, live **"Verify & Load Models"** discovery, and **Auto-fallback** if a selected model is busy or timed out.
- **Dark-Mode Academic UI**:
  - High-contrast dark slate interface designed for long study sessions, with sample loaders, live word/character counters, session history drawer, prompt inspection, copy, and Markdown export (`.md`).
- **Zero External Dependencies**:
  - Runs directly on Python 3.12+ standard library (`http.server`, `urllib.request`) with no `pip install` steps required.

---

## Quick Start

1. Make sure Python 3.10+ is installed (`python --version`).
2. Start the server from the project folder:
   ```bash
   python app.py
   ```
3. Open your browser to:
   ```text
   http://127.0.0.1:8000
   ```
4. Add your Gemini API key in either of two ways:
   - **In `.env` (Recommended):** Open the `.env` file in the project root and paste your key after `GEMINI_API_KEY=` (you can also set `PORT` or `HOST` there).
   - **In the UI:** Paste your **Gemini** API key directly in the **API Settings** bar at the top.
5. Pick a study mode, paste your notes or click **Load Sample**, and click **Generate**.

---

## How the App Works (Architecture)

```text
Browser UI (static/index.html, styles.css, app.js)
   │
   │  POST /api/generate  (mode, provider, model, apiKey, content, options)
   ▼
Python Server (app.py)
   ├─► prompts.py: Validates inputs & builds (system_instruction, user_prompt)
   ├─► Forwards request over HTTPS to Gemini v1beta or OpenAI Chat Completions
   └─► Maps upstream errors / parses structured JSON quiz -> returns clean JSON
```

Why use a local Python backend instead of calling APIs only from browser JavaScript?
- Avoids browser CORS restrictions across LLM providers.
- Keeps API keys out of URL query strings (uses `x-goog-api-key` and `Authorization: Bearer` headers).
- Performs reliable server-side validation, timeout control, and standardized error mapping.

---

## Prompt Design Structure (`prompts.py`)

Every study mode builds a two-part `PromptSpec`:

1. **System Instruction (Role & Guardrails)**:
   - Sets an academic role (e.g., study assistant, assessment designer, writing tutor) and rules such as staying grounded in the student's notes and returning structured Markdown or strict JSON.
2. **User Prompt (Task + Delimiters + Output Contract)**:
   - Specifies the exact task and selected options (style, difficulty, question count, or depth).
   - Wraps user-supplied text in explicit XML-style tags (`<student_notes>...</student_notes>`, `<student_draft>...</student_draft>`, etc.) to separate instructions from raw student content.
   - Enforces predictable output sections (or strict JSON schema for interactive quizzes).

You can inspect the exact system and user prompt sent for any result by clicking **Prompt Structure** in the output header.

---

## Input Validation & Error Handling

- **Client + Server Validation**:
  - Rejects missing, whitespace-only, or malformed API keys and invalid custom base URLs.
  - Blocks empty submissions and enforces mode-appropriate minimum lengths (`20` chars for Summarizer/Quiz, `15` chars for Answer Improver, `2` chars for Concept Explainer) and a `40,000`-character upper bound.
  - Validates model IDs against safe character patterns before constructing upstream URLs.
- **API Error Handling (`app.py`)**:
  - `401 / 403`: Clear authentication error with API key check guidance.
  - `404`: Model not found guidance with prompt to click *Verify & Load Models*.
  - `429`: Rate-limit / quota exceeded guidance suggesting lighter models (`gemini-4-hydrogen` or `gemini-3.8-flash`).
  - `400` / Safety block (`promptFeedback.blockReason` or `finishReason`): Clean policy/parameter feedback without crashes.
  - Network failures & 60s timeouts: Clear offline/timeout notice with a **Retry Request** button.
  - Quiz JSON fallback: If a model wraps JSON in markdown fences or returns plain text, `_extract_quiz_json` safely extracts valid JSON or falls back cleanly to Markdown rendering.

---

## Running Tests

Run the built-in test suite:

```bash
python -m unittest discover -s tests -v
```
