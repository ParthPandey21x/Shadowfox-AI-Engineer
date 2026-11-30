"""Application configuration, constants, and API key management for doczee."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

APP_NAME = "doczee"
APP_TAGLINE = "Grounded Document Q&A with Embeddings & Semantic Retrieval"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
AVAILABLE_CHAT_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
)
AVAILABLE_EMBEDDING_MODELS: tuple[str, ...] = (
    "gemini-embedding-2",
    "gemini-embedding-001",
)
PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {"your_gemini_api_key_here", "your-api-key-here"}
)

# Supported upload types and validation bounds
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md")
MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 1_500

# Chunking & retrieval defaults
DEFAULT_CHUNK_SIZE = 900
MIN_CHUNK_SIZE = 250
MAX_CHUNK_SIZE = 2_400

DEFAULT_CHUNK_OVERLAP = 150
MIN_CHUNK_OVERLAP = 0
MAX_CHUNK_OVERLAP = 600

DEFAULT_TOP_K = 4
MIN_TOP_K = 1
MAX_TOP_K = 10

DEFAULT_MIN_SIMILARITY = 0.25


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration resolved from environment or UI overrides."""

    api_key: str | None
    model_name: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    @property
    def is_placeholder_key(self) -> bool:
        """Return True if the configured key matches a template placeholder."""
        return bool(
            self.api_key and self.api_key.strip().lower() in PLACEHOLDER_API_KEYS
        )

    @property
    def has_api_key(self) -> bool:
        """Return True when a non-empty, non-placeholder API key is configured."""
        return bool(self.api_key and self.api_key.strip()) and not self.is_placeholder_key

    @property
    def masked_key(self) -> str:
        """Return a safe masked representation of the API key for UI display."""
        if not self.has_api_key or not self.api_key:
            return "Not configured"
        raw = self.api_key.strip()
        if len(raw) <= 8:
            return "*" * len(raw)
        return f"{raw[:4]}...{raw[-4:]}"


def load_config(
    env_path: Path | None = None,
    override_api_key: str | None = None,
    override_model: str | None = None,
    override_embedding_model: str | None = None,
) -> AppConfig:
    """Load runtime configuration from `.env` / environment and optional UI overrides."""
    target_env = env_path if env_path is not None else ENV_FILE_PATH
    existing_key = os.getenv("GEMINI_API_KEY", "").strip()
    should_override = not existing_key or existing_key.lower() in PLACEHOLDER_API_KEYS

    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=should_override)

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    env_embed_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )

    resolved_key = (
        override_api_key.strip()
        if override_api_key and override_api_key.strip()
        else (env_key if env_key else None)
    )
    resolved_model = (
        override_model.strip()
        if override_model and override_model.strip()
        else env_model
    )
    resolved_embed = (
        override_embedding_model.strip()
        if override_embedding_model and override_embedding_model.strip()
        else env_embed_model
    )

    return AppConfig(
        api_key=resolved_key,
        model_name=resolved_model,
        embedding_model=resolved_embed,
    )


def save_api_key_to_env(api_key: str, env_path: Path | None = None) -> Path:
    """Persist GEMINI_API_KEY to `.env` without clobbering other settings."""
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("Cannot save an empty API key.")
    if cleaned.lower() in PLACEHOLDER_API_KEYS:
        raise ValueError("Cannot save a placeholder API key.")

    target_env = env_path if env_path is not None else ENV_FILE_PATH
    lines: list[str] = []
    if target_env.is_file():
        lines = target_env.read_text(encoding="utf-8").splitlines()

    updated_lines: list[str] = []
    replaced = False
    for line in lines:
        if line.strip().startswith("GEMINI_API_KEY="):
            updated_lines.append(f"GEMINI_API_KEY={cleaned}")
            replaced = True
        else:
            updated_lines.append(line)

    if not replaced:
        updated_lines.append(f"GEMINI_API_KEY={cleaned}")

    target_env.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    os.environ["GEMINI_API_KEY"] = cleaned
    return target_env
