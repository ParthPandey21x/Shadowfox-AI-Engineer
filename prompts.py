"""Prompt templates and input validation for StudyForge AI."""

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
import re

MAX_INPUT_CHARS = 40_000
MAX_CONTEXT_CHARS = 4_000
MIN_NOTES_CHARS = 20
MIN_ANSWER_CHARS = 15
MIN_TOPIC_CHARS = 2

VALID_MODES = ("summarize", "quiz", "improve", "explain")
VALID_PROVIDERS = ("gemini", "openai")

DEFAULT_MODELS = {
    "gemini": [
        {
            "id": "gemini-3.5-flash-lite",
            "label": "Gemini 3.5 Flash Lite (Fast & Reliable Default)",
            "recommended": True,
        },
        {
            "id": "gemini-3.1-flash-lite",
            "label": "Gemini 3.1 Flash Lite (Fast & Lightweight)",
            "recommended": False,
        },
        {
            "id": "gemini-3-flash-preview",
            "label": "Gemini 3 Flash Preview (Balanced Reasoning)",
            "recommended": False,
        },
        {
            "id": "gemini-3.8-flash",
            "label": "Gemini 3.8 Flash (High-Efficiency)",
            "recommended": False,
        },
        {
            "id": "gemini-3.7-flash",
            "label": "Gemini 3.7 Flash",
            "recommended": False,
        },
        {
            "id": "gemini-3.6-flash",
            "label": "Gemini 3.6 Flash",
            "recommended": False,
        },
        {
            "id": "gemini-3.5-flash",
            "label": "Gemini 3.5 Flash",
            "recommended": False,
        },
        {
            "id": "gemini-3.1-pro-preview",
            "label": "Gemini 3.1 Pro Preview (Deep Analysis)",
            "recommended": False,
        },
        {
            "id": "gemini-4-hydrogen",
            "label": "Gemini 4 Hydrogen (Frontier Lightweight)",
            "recommended": False,
        },
        {
            "id": "gemini-4-neon",
            "label": "Gemini 4 Neon (Fast Coding & Analysis)",
            "recommended": False,
        },
        {
            "id": "gemini-4-argon",
            "label": "Gemini 4 Argon (Deep Multi-Step Study)",
            "recommended": False,
        },
        {
            "id": "gemini-4-carbon",
            "label": "Gemini 4 Carbon (Frontier Flagship)",
            "recommended": False,
        },
        {
            "id": "gemini-flash-latest",
            "label": "Gemini Flash Latest (Alias)",
            "recommended": False,
        },
        {
            "id": "gemini-pro-latest",
            "label": "Gemini Pro Latest (Alias)",
            "recommended": False,
        },
        {
            "id": "gemma-4-31b-it",
            "label": "Gemma 4 31B IT (Open Model)",
            "recommended": False,
        },
        {
            "id": "gemma-4-26b-a4b-it",
            "label": "Gemma 4 26B A4B IT (Open Model)",
            "recommended": False,
        },
    ],
}

MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")


class ValidationError(ValueError):
    """Raised when user input fails validation checks."""

    def __init__(self, message: str, field: str | None = None, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.field = field
        self.hint = hint


@dataclass(frozen=True)
class PromptSpec:
    """Structured prompt payload sent to an LLM provider."""

    mode: str
    mode_label: str
    system_instruction: str
    user_prompt: str
    expects_json: bool = False


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValidationError(
            "Custom API base URL must be a valid http:// or https:// URL.",
            field="baseUrl",
            hint="Example: https://api.openai.com/v1",
        )
    return cleaned


def validate_api_settings(
    provider: Any,
    model: Any,
    api_key: Any,
    base_url: Any = None,
    env_fallback_key: str = "",
) -> dict[str, str]:
    """Validate provider, model identifier, API key, and optional base URL."""
    if not isinstance(provider, str) or provider.strip().lower() not in VALID_PROVIDERS:
        raise ValidationError(
            "Unsupported AI provider selected.",
            field="provider",
            hint="Choose either 'gemini' or 'openai'.",
        )
    clean_provider = provider.strip().lower()

    if not isinstance(model, str) or not model.strip():
        raise ValidationError(
            "Please select or enter a model ID.",
            field="model",
            hint="Example: gemini-4-hydrogen or gpt-6.2-sol.",
        )
    clean_model = model.strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/") :]
    if not MODEL_ID_PATTERN.match(clean_model):
        raise ValidationError(
            "Model ID contains invalid characters.",
            field="model",
            hint="Use letters, numbers, dots, hyphens, colons, or underscores only.",
        )

    raw_key = api_key if isinstance(api_key, str) else ""
    clean_key = raw_key.strip() or env_fallback_key.strip()
    if not clean_key:
        raise ValidationError(
            "An API key is required to run AI requests.",
            field="apiKey",
            hint="Paste your API key in the API Settings bar at the top.",
        )
    if len(clean_key) < 10 or any(ch.isspace() for ch in clean_key):
        raise ValidationError(
            "The API key looks invalid or incomplete.",
            field="apiKey",
            hint="Make sure there are no spaces and you pasted the full key.",
        )

    clean_base_url = ""
    if clean_provider == "openai":
        if isinstance(base_url, str) and base_url.strip():
            clean_base_url = _validate_base_url(base_url)
        else:
            clean_base_url = "https://api.openai.com/v1"

    return {
        "provider": clean_provider,
        "model": clean_model,
        "api_key": clean_key,
        "base_url": clean_base_url,
    }


def validate_generation_payload(
    payload: Any,
    env_keys: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate the full /api/generate request payload."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    mode = payload.get("mode")
    if not isinstance(mode, str) or mode.strip().lower() not in VALID_MODES:
        raise ValidationError(
            "Please choose a valid study mode (Summarize, Quiz, Improve, or Explain).",
            field="mode",
        )
    clean_mode = mode.strip().lower()

    provider = payload.get("provider", "gemini")
    clean_provider_key = (
        provider.strip().lower() if isinstance(provider, str) else "gemini"
    )
    fallback_key = (env_keys or {}).get(clean_provider_key, "")

    api_settings = validate_api_settings(
        provider=provider,
        model=payload.get("model"),
        api_key=payload.get("apiKey", ""),
        base_url=payload.get("baseUrl", ""),
        env_fallback_key=fallback_key,
    )

    raw_content = payload.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ValidationError(
            "Please enter your notes, draft answer, or study topic before generating.",
            field="content",
        )
    clean_content = raw_content.strip()

    if len(clean_content) > MAX_INPUT_CHARS:
        raise ValidationError(
            f"Input is too long ({len(clean_content):,} characters). Maximum allowed is {MAX_INPUT_CHARS:,}.",
            field="content",
            hint="Split very long chapters into smaller sections.",
        )

    min_len = {
        "summarize": MIN_NOTES_CHARS,
        "quiz": MIN_NOTES_CHARS,
        "improve": MIN_ANSWER_CHARS,
        "explain": MIN_TOPIC_CHARS,
    }[clean_mode]

    if len(clean_content) < min_len:
        mode_hints = {
            "summarize": f"Paste at least {MIN_NOTES_CHARS} characters of notes so there is enough material to summarize.",
            "quiz": f"Enter at least {MIN_NOTES_CHARS} characters of notes or topic details to build quiz questions.",
            "improve": f"Enter at least {MIN_ANSWER_CHARS} characters for your draft answer.",
            "explain": f"Enter at least {MIN_TOPIC_CHARS} characters for the concept you want explained.",
        }
        raise ValidationError(
            f"Input is too short for {clean_mode} mode (minimum {min_len} characters).",
            field="content",
            hint=mode_hints[clean_mode],
        )

    raw_question_ctx = payload.get("questionContext", "")
    if raw_question_ctx is None:
        raw_question_ctx = ""
    if not isinstance(raw_question_ctx, str):
        raise ValidationError("Question context must be text.", field="questionContext")
    clean_question_ctx = raw_question_ctx.strip()
    if len(clean_question_ctx) > MAX_CONTEXT_CHARS:
        raise ValidationError(
            f"Question context exceeds {MAX_CONTEXT_CHARS:,} characters.",
            field="questionContext",
        )

    options = payload.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValidationError("Options must be an object.", field="options")

    clean_options = _normalize_mode_options(clean_mode, options)

    return {
        **api_settings,
        "mode": clean_mode,
        "content": clean_content,
        "question_context": clean_question_ctx,
        "options": clean_options,
    }


def _normalize_mode_options(mode: str, options: dict[str, Any]) -> dict[str, Any]:
    if mode == "summarize":
        style = str(options.get("style", "detailed")).strip().lower()
        if style not in ("brief", "detailed", "cornell"):
            style = "detailed"
        return {"style": style}

    if mode == "quiz":
        q_type = str(options.get("questionType", "mcq")).strip().lower()
        if q_type not in ("mcq", "short", "mixed"):
            q_type = "mcq"
        difficulty = str(options.get("difficulty", "intermediate")).strip().lower()
        if difficulty not in ("beginner", "intermediate", "exam"):
            difficulty = "intermediate"
        try:
            count = int(options.get("count", 5))
        except (TypeError, ValueError):
            count = 5
        count = max(3, min(10, count))
        return {"questionType": q_type, "difficulty": difficulty, "count": count}

    if mode == "improve":
        goal = str(options.get("goal", "academic")).strip().lower()
        if goal not in ("clarity", "academic", "concise"):
            goal = "academic"
        return {"goal": goal}

    # mode == "explain"
    level = str(options.get("level", "intro")).strip().lower()
    if level not in ("eli5", "intro", "university"):
        level = "intro"
    return {"level": level}


def build_prompt(
    mode: str,
    content: str,
    options: dict[str, Any],
    question_context: str = "",
) -> PromptSpec:
    """Build a structured, task-specific prompt for the chosen student utility mode."""
    if mode == "summarize":
        style = options.get("style", "detailed")
        style_instructions = {
            "brief": (
                "Keep the summary ultra-concise (5-8 high-signal bullets) focused only on core ideas "
                "and essential exam facts."
            ),
            "detailed": (
                "Produce a structured study sheet with clear headings, bulleted concepts, key definitions, "
                "and practical exam takeaways."
            ),
            "cornell": (
                "Organize the output in Cornell Notes style: Cue Questions (study prompts), "
                "Detailed Notes paired with each cue, and a 3-4 sentence Bottom Summary."
            ),
        }[style]

        system_instruction = (
            "You are an expert academic study assistant. Your job is to transform raw student lecture "
            "notes or textbook passages into clear, accurate, revision-ready study material. "
            "Stay faithful to the provided text, avoid inventing unsupported claims, and use clean Markdown."
        )
        user_prompt = (
            f"Task: Summarize the student's study notes.\n"
            f"Formatting Style: {style_instructions}\n\n"
            "Required Markdown Sections:\n"
            "1. ### Core Overview (2-3 sentences capturing the big picture)\n"
            "2. ### Key Concepts & Mechanisms (well-organized bullets with bolded key terms)\n"
            "3. ### Important Definitions / Formulas (only if present or directly implied; otherwise state 'None explicitly listed')\n"
            "4. ### Quick Exam Takeaways (3-4 actionable revision points)\n\n"
            f"<student_notes>\n{content}\n</student_notes>"
        )
        return PromptSpec(
            mode="summarize",
            mode_label="Note Summarizer",
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            expects_json=False,
        )

    if mode == "quiz":
        count = options.get("count", 5)
        q_type = options.get("questionType", "mcq")
        difficulty = options.get("difficulty", "intermediate")

        type_rule = {
            "mcq": "Every question MUST have type 'mcq' with exactly 4 plausible answer choices in 'options'.",
            "short": "Every question MUST have type 'short' with an empty array [] for 'options' and a concise model answer.",
            "mixed": "Mix 'mcq' (4 options) and 'short' (empty options []) questions evenly.",
        }[q_type]

        difficulty_rule = {
            "beginner": "Focus on foundational recall and basic understanding.",
            "intermediate": "Test conceptual understanding and application.",
            "exam": "Include analytical, edge-case, or multi-step exam-style questions.",
        }[difficulty]

        system_instruction = (
            "You are a rigorous educational assessment designer. Create accurate, unambiguous practice "
            "questions grounded in the student's study material. Output ONLY valid JSON matching the requested schema, "
            "with no markdown commentary before or after the JSON object."
        )
        user_prompt = (
            f"Task: Generate {count} study quiz questions from the content below.\n"
            f"Question Format Rule: {type_rule}\n"
            f"Difficulty Level ({difficulty}): {difficulty_rule}\n\n"
            "Return ONLY a single valid JSON object with this exact shape:\n"
            "{\n"
            '  "title": "Short descriptive quiz title",\n'
            '  "questions": [\n'
            "    {\n"
            '      "id": 1,\n'
            '      "type": "mcq",\n'
            '      "question": "Clear question text?",\n'
            '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
            '      "answer": "Exact text of the correct option (for mcq) or concise model answer (for short)",\n'
            '      "explanation": "1-2 sentences explaining why the answer is correct."\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"<study_material>\n{content}\n</study_material>"
        )
        return PromptSpec(
            mode="quiz",
            mode_label="Quiz Generator",
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            expects_json=True,
        )

    if mode == "improve":
        goal = options.get("goal", "academic")
        goal_instruction = {
            "clarity": "Prioritize crystal-clear phrasing, logical flow, grammar, and removing ambiguity.",
            "academic": "Upgrade vocabulary, evidence/reasoning structure, and depth suitable for graded assignments or exams.",
            "concise": "Tighten wording for maximum precision and punchiness without losing key technical meaning.",
        }[goal]

        context_block = (
            f"<assignment_question>\n{question_context}\n</assignment_question>\n\n"
            if question_context
            else "<assignment_question>\n(No specific prompt/question provided — evaluate the draft on its own merits.)\n</assignment_question>\n\n"
        )

        system_instruction = (
            "You are a supportive academic writing and exam-prep tutor. Help students turn weak or rough "
            "draft answers into strong, well-structured responses while teaching them why the improvements work. "
            "Preserve the student's intended meaning and never fabricate fake citations or data."
        )
        user_prompt = (
            f"Task: Review and improve the student's draft answer.\n"
            f"Optimization Goal ({goal}): {goal_instruction}\n\n"
            "Required Markdown Sections:\n"
            "1. ### Quick Diagnostic (1-2 sentences rating current clarity, completeness, and accuracy)\n"
            "2. ### What Was Missing or Weak (2-4 specific, constructive bullet points)\n"
            "3. ### Improved Answer (a polished, ready-to-study rewrite)\n"
            "4. ### Why This Version Scores Higher (brief comparison explaining the structural/content upgrades)\n\n"
            f"{context_block}"
            f"<student_draft>\n{content}\n</student_draft>"
        )
        return PromptSpec(
            mode="improve",
            mode_label="Answer Improver",
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            expects_json=False,
        )

    # mode == "explain"
    level = options.get("level", "intro")
    level_instruction = {
        "eli5": "Explain as if teaching a curious beginner with zero jargon—use intuitive everyday analogies.",
        "intro": "Explain at an introductory high-school or first-year college level with clear definitions and intuition.",
        "university": "Explain rigorously at an upper-level university standard, including formal terminology and edge cases.",
    }[level]

    system_instruction = (
        "You are a patient, crystal-clear STEM and humanities tutor. Break down confusing topics into "
        "intuitive building blocks, concrete examples, and common misconceptions."
    )
    user_prompt = (
        f"Task: Explain the following concept or passage.\n"
        f"Target Depth ({level}): {level_instruction}\n\n"
        "Required Markdown Sections:\n"
        "1. ### Core Idea in Plain English\n"
        "2. ### Intuitive Analogy\n"
        "3. ### Step-by-Step Breakdown\n"
        "4. ### Concrete Worked Example\n"
        "5. ### Common Misconceptions to Avoid\n\n"
        f"<concept_or_excerpt>\n{content}\n</concept_or_excerpt>"
    )
    return PromptSpec(
        mode="explain",
        mode_label="Concept Explainer",
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        expects_json=False,
    )
