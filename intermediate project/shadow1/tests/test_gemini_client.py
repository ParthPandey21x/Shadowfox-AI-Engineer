"""Tests for GeminiClient text generation, embedding batching, and error mapping."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from src.config import AppConfig
from src.gemini_client import GeminiClient, GeminiServiceError


def _fake_api_error(code: int, message: str) -> genai_errors.APIError:
    err = genai_errors.APIError.__new__(genai_errors.APIError)
    err.code = code
    err.message = message
    Exception.__init__(err, message)
    return err


def test_missing_and_placeholder_api_key_raise_clear_errors() -> None:
    missing_client = GeminiClient(config=AppConfig(api_key=None))
    with pytest.raises(GeminiServiceError, match="missing"):
        missing_client.embed_query("test")

    placeholder_client = GeminiClient(config=AppConfig(api_key="your_gemini_api_key_here"))
    with pytest.raises(GeminiServiceError, match="placeholder"):
        placeholder_client.generate_text("hello")


def test_embed_texts_batches_and_extracts_vectors() -> None:
    mock_sdk = MagicMock()

    def fake_embed(model, contents, config):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(i), 1.0]) for i, _ in enumerate(contents)]
        )

    mock_sdk.models.embed_content.side_effect = fake_embed
    client = GeminiClient(config=AppConfig(api_key="AIzaTest"), sdk_client=mock_sdk)

    texts = [f"chunk {i}" for i in range(65)]
    vectors = client.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    assert len(vectors) == 65
    assert mock_sdk.models.embed_content.call_count == 2  # 50 + 15 batching


def test_embed_texts_splits_mismatched_batch() -> None:
    mock_sdk = MagicMock()

    def fake_embed(model, contents, config):
        if len(contents) > 1:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])])

    mock_sdk.models.embed_content.side_effect = fake_embed
    client = GeminiClient(config=AppConfig(api_key="AIzaTest"), sdk_client=mock_sdk)

    vectors = client.embed_texts(["a", "b", "c"], task_type="RETRIEVAL_DOCUMENT")

    assert len(vectors) == 3
    assert mock_sdk.models.embed_content.call_count == 5


def test_embed_texts_falls_back_after_response_count_mismatch() -> None:
    mock_sdk = MagicMock()
    calls: list[str] = []

    def fake_embed(model, contents, config):
        calls.append(model)
        if model == "gemini-embedding-2":
            return SimpleNamespace(embeddings=[])
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[float(i), 1.0])
                for i, _ in enumerate(contents)
            ]
        )

    mock_sdk.models.embed_content.side_effect = fake_embed
    client = GeminiClient(
        config=AppConfig(
            api_key="AIzaTest",
            embedding_model="gemini-embedding-2",
        ),
        sdk_client=mock_sdk,
    )

    vectors = client.embed_texts(["a", "b"], task_type="RETRIEVAL_DOCUMENT")

    assert len(vectors) == 2
    assert calls[-1] == "gemini-embedding-001"
    assert client.last_used_embedding_model == "gemini-embedding-001"


def test_generate_text_maps_rate_limit_and_auth_errors() -> None:
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = _fake_api_error(429, "Quota exceeded")
    client = GeminiClient(config=AppConfig(api_key="AIzaTest"), sdk_client=mock_sdk)

    with pytest.raises(GeminiServiceError, match="Rate limit or quota"):
        client.generate_text("prompt")

    mock_sdk.models.generate_content.side_effect = _fake_api_error(401, "Invalid API key")
    with pytest.raises(GeminiServiceError, match="Authentication failed"):
        client.generate_text("prompt")


def test_generate_text_falls_back_on_transient_503() -> None:
    mock_sdk = MagicMock()
    calls: list[str] = []

    def side_effect(model, contents, config):
        calls.append(model)
        if len(calls) == 1:
            raise _fake_api_error(503, "High demand")
        return SimpleNamespace(text="Fallback answer [S1]")

    mock_sdk.models.generate_content.side_effect = side_effect
    client = GeminiClient(
        config=AppConfig(api_key="AIzaTest", model_name="gemini-4-hydrogen"),
        sdk_client=mock_sdk,
    )

    text = client.generate_text("prompt")
    assert text == "Fallback answer [S1]"
    assert len(calls) == 2
    assert client.last_used_model == calls[1]


def test_verify_connection_returns_dimension() -> None:
    mock_sdk = MagicMock()
    mock_sdk.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]
    )
    client = GeminiClient(config=AppConfig(api_key="AIzaTest"), sdk_client=mock_sdk)
    assert client.verify_connection() == 3
