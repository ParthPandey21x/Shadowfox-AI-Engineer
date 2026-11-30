"""Gemini API wrapper supporting text generation, embeddings, and automatic fallback.

Uses the official `google-genai` SDK (`from google import genai`) with bounded
HTTP timeouts and automatic fallback across healthy latest Gemini models when a
transient 429/503/504 demand spike occurs.
"""

from __future__ import annotations

from collections.abc import Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import (
    AVAILABLE_CHAT_MODELS,
    AVAILABLE_EMBEDDING_MODELS,
    AppConfig,
    load_config,
)

_EMBED_BATCH_SIZE = 50
_HTTP_TIMEOUT_MS = 25_000
_TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({404, 429, 500, 502, 503, 504})


class GeminiServiceError(RuntimeError):
    """User-facing error raised when the Gemini API cannot fulfill a request."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiClient:
    """Thin, testable wrapper around `google.genai.Client` for generation & embeddings."""

    def __init__(
        self,
        config: AppConfig | None = None,
        sdk_client: genai.Client | None = None,
    ) -> None:
        self.config = config or load_config()
        self._sdk_client = sdk_client
        self.last_used_model: str = self.config.model_name
        self.last_used_embedding_model: str = self.config.embedding_model

    def _get_sdk_client(self) -> genai.Client:
        """Lazily construct the GenAI client after verifying the API key."""
        if self._sdk_client is not None:
            return self._sdk_client

        if self.config.is_placeholder_key:
            raise GeminiServiceError(
                "Gemini API key is still set to a placeholder. "
                "Enter your key in the API Key panel or in your .env file."
            )

        if not self.config.has_api_key:
            raise GeminiServiceError(
                "Gemini API key is missing. Add your key in the API Key setup panel "
                "or set GEMINI_API_KEY in .env and try again."
            )

        self._sdk_client = genai.Client(
            api_key=self.config.api_key,
            http_options=types.HttpOptions(
                timeout=_HTTP_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )
        return self._sdk_client

    def _execute_sdk_call(self, action):
        """Run a Gemini SDK call with unified network and API error mapping."""
        try:
            return action()
        except genai_errors.APIError as exc:
            raise _map_api_error(exc) from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise GeminiServiceError(
                "Network error while contacting the Gemini API. Please check your "
                "internet connection and try again."
            ) from exc
        except Exception as exc:  # noqa: BLE001 - normalize unexpected SDK errors
            raise GeminiServiceError(
                f"Unexpected error communicating with Gemini: {exc}"
            ) from exc

    @staticmethod
    def _candidate_order(primary: str, fallbacks: tuple[str, ...]) -> list[str]:
        """Build deduplicated candidate model sequence starting with `primary`."""
        seen: list[str] = [primary]
        for model in fallbacks:
            if model not in seen:
                seen.append(model)
        return seen

    @staticmethod
    def _should_fallback(exc: GeminiServiceError) -> bool:
        """Return True when retrying another healthy model is safe and helpful."""
        if exc.status_code in (400, 401, 403):
            return False
        if exc.status_code in _TRANSIENT_STATUS_CODES:
            return True
        lowered = str(exc).lower()
        return any(
            token in lowered
            for token in (
                "network",
                "timeout",
                "unavailable",
                "rate limit",
                "quota",
                "deadline",
                "embedding response count",
                "empty embedding vector",
            )
        )

    def _embed_batch(
        self,
        client: genai.Client,
        embed_model: str,
        batch: list[str],
        embed_config: types.EmbedContentConfig,
    ) -> list[list[float]]:
        """Embed a batch, splitting it when the provider omits response items."""
        response = self._execute_sdk_call(
            lambda: client.models.embed_content(
                model=embed_model,
                contents=batch,
                config=embed_config,
            )
        )
        batch_embeddings = getattr(response, "embeddings", None) or []
        if len(batch_embeddings) != len(batch):
            if len(batch) > 1:
                midpoint = len(batch) // 2
                return self._embed_batch(
                    client,
                    embed_model,
                    batch[:midpoint],
                    embed_config,
                ) + self._embed_batch(
                    client,
                    embed_model,
                    batch[midpoint:],
                    embed_config,
                )
            raise GeminiServiceError(
                "Embedding response count did not match the submitted batch."
            )

        vectors: list[list[float]] = []
        for emb in batch_embeddings:
            values = list(getattr(emb, "values", None) or [])
            if not values:
                raise GeminiServiceError(
                    "Gemini returned an empty embedding vector."
                )
            vectors.append(values)
        return vectors

    def generate_text(
        self,
        user_prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a grounded Markdown/text response with automatic fallback on demand spikes."""
        client = self._get_sdk_client()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        candidates = self._candidate_order(self.config.model_name, AVAILABLE_CHAT_MODELS)
        last_error: GeminiServiceError | None = None

        for model_name in candidates:
            try:
                response = self._execute_sdk_call(
                    lambda m=model_name: client.models.generate_content(
                        model=m,
                        contents=user_prompt,
                        config=gen_config,
                    )
                )
            except GeminiServiceError as exc:
                last_error = exc
                if not self._should_fallback(exc):
                    raise
                continue

            text = (response.text or "").strip()
            if not text:
                last_error = GeminiServiceError(
                    "Gemini returned an empty response. Try rephrasing your question."
                )
                continue
            self.last_used_model = model_name
            return text

        assert last_error is not None
        raise last_error

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        model: str | None = None,
    ) -> list[list[float]]:
        """Generate dense embedding vectors for one or more text segments."""
        cleaned = [text.strip() for text in texts if text and text.strip()]
        if not cleaned:
            raise GeminiServiceError("Cannot generate embeddings for empty text.")

        client = self._get_sdk_client()
        embed_config = types.EmbedContentConfig(task_type=task_type)
        # If caller pins a specific model (e.g. matching an indexed corpus), keep it pinned.
        candidates = (
            [model]
            if model
            else self._candidate_order(self.config.embedding_model, AVAILABLE_EMBEDDING_MODELS)
        )
        last_error: GeminiServiceError | None = None

        for embed_model in candidates:
            try:
                vectors: list[list[float]] = []
                for start in range(0, len(cleaned), _EMBED_BATCH_SIZE):
                    batch = cleaned[start : start + _EMBED_BATCH_SIZE]
                    vectors.extend(
                        self._embed_batch(
                            client,
                            embed_model,
                            batch,
                            embed_config,
                        )
                    )
                self.last_used_embedding_model = embed_model
                return vectors
            except GeminiServiceError as exc:
                last_error = exc
                if model or not self._should_fallback(exc):
                    raise
                continue

        assert last_error is not None
        raise last_error

    def embed_query(self, query: str, model: str | None = None) -> list[float]:
        """Generate a query-optimized embedding vector."""
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY", model=model)[0]

    def verify_connection(self) -> int:
        """Verify the configured API key by generating a tiny test query embedding."""
        vector = self.embed_query("doczee connection check")
        return len(vector)


def _map_api_error(exc: genai_errors.APIError) -> GeminiServiceError:
    """Translate `google.genai.errors.APIError` into actionable messages."""
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    lowered = message.lower()

    if code in (401, 403) or "api key" in lowered or "permission" in lowered:
        return GeminiServiceError(
            "Authentication failed: your GEMINI_API_KEY appears invalid or lacks "
            "permission. Verify your key in Google AI Studio.",
            status_code=code,
        )
    if code == 429 or "quota" in lowered or "rate limit" in lowered:
        return GeminiServiceError(
            "Rate limit or quota reached for the Gemini API. Please wait a moment "
            "and try again.",
            status_code=429,
        )
    if code == 404:
        return GeminiServiceError(
            f"Requested Gemini model was not found ({message}). Check model selection.",
            status_code=404,
        )
    if code == 400:
        return GeminiServiceError(
            f"Gemini rejected the request as invalid ({message}). Try adjusting your input.",
            status_code=400,
        )
    if isinstance(code, int) and code >= 500:
        return GeminiServiceError(
            "Gemini service is temporarily unavailable. Please try again shortly.",
            status_code=code,
        )

    return GeminiServiceError(
        f"Gemini API error ({code or 'unknown'}): {message}",
        status_code=code if isinstance(code, int) else None,
    )
