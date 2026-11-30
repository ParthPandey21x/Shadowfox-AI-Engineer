"""Tests for doczee configuration loading and API key persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL,
    AppConfig,
    load_config,
    save_api_key_to_env,
)


def test_load_config_reads_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=AIzaTestKey123456\n"
        "GEMINI_MODEL=gemini-3.6-flash\n"
        "GEMINI_EMBEDDING_MODEL=gemini-embedding-001\n",
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file)
    assert cfg.has_api_key is True
    assert cfg.api_key == "AIzaTestKey123456"
    assert cfg.model_name == "gemini-3.6-flash"
    assert cfg.embedding_model == "gemini-embedding-001"
    assert cfg.masked_key == "AIza...3456"


def test_load_config_ui_override_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)
    cfg = load_config(
        env_path=tmp_path / "missing.env",
        override_api_key="AIzaUiProvided9999",
        override_model="gemini-3.6-flash",
    )
    assert cfg.has_api_key is True
    assert cfg.api_key == "AIzaUiProvided9999"
    assert cfg.model_name == "gemini-3.6-flash"
    assert cfg.embedding_model == DEFAULT_EMBEDDING_MODEL


def test_placeholder_key_detected() -> None:
    cfg = AppConfig(api_key="your_gemini_api_key_here", model_name=DEFAULT_MODEL)
    assert cfg.is_placeholder_key is True
    assert cfg.has_api_key is False
    assert cfg.masked_key == "Not configured"


def test_save_api_key_to_env_updates_existing_line(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=your_gemini_api_key_here\nGEMINI_MODEL=gemini-3.8-flash\n",
        encoding="utf-8",
    )

    save_api_key_to_env("AIzaSavedKey7777", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=AIzaSavedKey7777" in content
    assert "GEMINI_MODEL=gemini-3.8-flash" in content


def test_save_api_key_rejects_placeholder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="placeholder"):
        save_api_key_to_env("your_gemini_api_key_here", env_path=tmp_path / ".env")
