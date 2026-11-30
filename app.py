"""StudyForge AI - Local HTTP server and multi-provider LLM gateway."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import json
import mimetypes
import os
import re
import socket
import sys
import urllib.error
import urllib.request

from prompts import (
    DEFAULT_MODELS,
    PromptSpec,
    ValidationError,
    build_prompt,
    validate_api_settings,
    validate_generation_payload,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DOTENV_PATH = BASE_DIR / ".env"
MAX_REQUEST_BYTES = 256 * 1024
REQUEST_TIMEOUT_SECONDS = 30

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)
NON_TEXT_MODEL_KEYWORDS = (
    "embedding",
    "aqa",
    "-image",
    "-tts",
    "transcribe",
    "lyria",
    "nano-banana",
    "robotics",
    "computer-use",
    "deep-research",
    "antigravity",
)


class UpstreamApiError(Exception):
    """Structured error raised when an LLM API call fails."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        hint: str = "",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.hint = hint


def parse_dotenv(dotenv_path: Path = DOTENV_PATH) -> dict[str, str]:
    """Parse key=value pairs from a .env file using standard library only."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values

    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return values

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            continue

        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()

        values[key] = val
    return values


def get_env_config(dotenv_path: Path = DOTENV_PATH) -> dict[str, str]:
    """Read configuration from process environment variables with .env file fallback."""
    dotenv_vals = parse_dotenv(dotenv_path)

    def read_var(name: str, default: str = "") -> str:
        env_val = os.environ.get(name, "").strip()
        if env_val:
            return env_val
        return dotenv_vals.get(name, default).strip()

    return {
        "GEMINI_API_KEY": read_var("GEMINI_API_KEY"),
        "OPENAI_API_KEY": read_var("OPENAI_API_KEY"),
        "OPENAI_BASE_URL": read_var("OPENAI_BASE_URL"),
        "HOST": read_var("HOST", "127.0.0.1"),
        "PORT": read_var("PORT", "8000"),
    }


def get_env_keys(dotenv_path: Path = DOTENV_PATH) -> dict[str, str]:
    """Read optional API keys from environment variables or .env file."""
    cfg = get_env_config(dotenv_path)
    return {
        "gemini": cfg["GEMINI_API_KEY"],
        "openai": cfg["OPENAI_API_KEY"],
    }


def _http_json_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute an HTTP JSON request using Python's standard library."""
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    data_bytes = None
    if body is not None:
        data_bytes = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json; charset=utf-8"

    request = urllib.request.Request(
        url=url,
        data=data_bytes,
        headers=req_headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw_err = ""
        try:
            raw_err = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw_err = ""
        raise _map_http_error(exc.code, raw_err) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise UpstreamApiError(
            status_code=504,
            code="TIMEOUT",
            message="The AI provider took too long to respond.",
            hint="Try a faster model (such as gemini-4-hydrogen or gemini-3.8-flash) or shorten your input.",
        ) from exc
    except urllib.error.URLError as exc:
        raise UpstreamApiError(
            status_code=502,
            code="NETWORK_ERROR",
            message=f"Could not reach the AI provider ({exc.reason}).",
            hint="Check your internet connection or custom Base URL and try again.",
        ) from exc
    except json.JSONDecodeError as exc:
        raise UpstreamApiError(
            status_code=502,
            code="INVALID_UPSTREAM_JSON",
            message="The AI provider returned an unreadable response.",
            hint="Please retry the request in a moment.",
        ) from exc


def _extract_provider_error_detail(raw_body: str) -> str:
    """Safely extract the human-readable error message from a provider JSON body."""
    if not raw_body:
        return ""
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                return err["message"].strip()
            if isinstance(err, str):
                return err.strip()
            if isinstance(parsed.get("message"), str):
                return parsed["message"].strip()
    except json.JSONDecodeError:
        pass
    return raw_body.strip()[:300]


def _map_http_error(status_code: int, raw_body: str) -> UpstreamApiError:
    """Translate upstream HTTP status codes into helpful student-facing errors."""
    detail = _extract_provider_error_detail(raw_body)
    detail_suffix = f" Details: {detail}" if detail else ""

    if status_code in (401, 403):
        return UpstreamApiError(
            status_code=401,
            code="AUTH_FAILED",
            message="Authentication failed: your API key was rejected or lacks permission.",
            hint="Verify your API key has no extra spaces, is active, and matches the selected provider."
            + detail_suffix,
        )
    if status_code == 404:
        return UpstreamApiError(
            status_code=404,
            code="MODEL_NOT_FOUND",
            message="The selected model or endpoint was not found.",
            hint="Click 'Verify & Load Models' to fetch models available to your key, or try gemini-4-hydrogen / gemini-3.8-flash."
            + detail_suffix,
        )
    if status_code == 429:
        return UpstreamApiError(
            status_code=429,
            code="RATE_LIMITED",
            message="Rate limit or quota exceeded for this API key.",
            hint="Wait 30-60 seconds, check your billing/free-tier quota, or switch to a lighter model."
            + detail_suffix,
        )
    if status_code == 400:
        return UpstreamApiError(
            status_code=400,
            code="BAD_UPSTREAM_REQUEST",
            message="The AI provider rejected the request parameters or input.",
            hint=(detail or "Check the selected model ID and shorten unusually long inputs."),
        )
    if status_code >= 500:
        return UpstreamApiError(
            status_code=503,
            code="PROVIDER_UNAVAILABLE",
            message=f"The AI provider is temporarily unavailable (HTTP {status_code}).",
            hint="This is an upstream outage or capacity spike. Please retry in a few seconds.",
        )

    return UpstreamApiError(
        status_code=502,
        code="UPSTREAM_ERROR",
        message=f"Unexpected response from AI provider (HTTP {status_code}).",
        hint=detail or "Please retry or switch models.",
    )


def _extract_quiz_json(text: str) -> dict[str, Any] | None:
    """Attempt to parse structured quiz JSON, stripping code fences if present."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict) or not isinstance(parsed.get("questions"), list):
        return None

    valid_questions = []
    for idx, q in enumerate(parsed["questions"], start=1):
        if not isinstance(q, dict):
            continue
        question_text = str(q.get("question", "")).strip()
        answer_text = str(q.get("answer", "")).strip()
        if not question_text or not answer_text:
            continue
        raw_options = q.get("options", [])
        options_list = (
            [str(opt).strip() for opt in raw_options if str(opt).strip()]
            if isinstance(raw_options, list)
            else []
        )
        q_type = str(q.get("type", "mcq" if options_list else "short")).strip().lower()
        if q_type not in ("mcq", "short"):
            q_type = "mcq" if options_list else "short"

        valid_questions.append(
            {
                "id": q.get("id", idx),
                "type": q_type,
                "question": question_text,
                "options": options_list,
                "answer": answer_text,
                "explanation": str(q.get("explanation", "")).strip(),
            }
        )

    if not valid_questions:
        return None

    return {
        "title": str(parsed.get("title", "Practice Quiz")).strip() or "Practice Quiz",
        "questions": valid_questions,
    }


def call_gemini(
    api_key: str,
    model: str,
    prompt: PromptSpec,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call Google Gemini v1beta generateContent endpoint."""
    url = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
    payload = {
        "systemInstruction": {
            "parts": [{"text": prompt.system_instruction}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt.user_prompt}],
            }
        ],
    }

    data = _http_json_request(
        url=url,
        method="POST",
        headers={"x-goog-api-key": api_key},
        body=payload,
        timeout=timeout,
    )

    prompt_feedback = data.get("promptFeedback")
    if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
        reason = prompt_feedback["blockReason"]
        raise UpstreamApiError(
            status_code=400,
            code="CONTENT_BLOCKED",
            message=f"The request was blocked by safety filters ({reason}).",
            hint="Rephrase or remove sensitive passages from your notes and try again.",
        )

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise UpstreamApiError(
            status_code=502,
            code="EMPTY_RESPONSE",
            message="Gemini returned no output candidates.",
            hint="Try adjusting your input or switching to another model.",
        )

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = first.get("finishReason", "")
    content_obj = first.get("content", {})
    parts = content_obj.get("parts", []) if isinstance(content_obj, dict) else []

    text_chunks = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("text"), str)
        and not part.get("thought", False)
    ]
    text_output = "\n".join(text_chunks).strip()

    if not text_output:
        if finish_reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT"):
            raise UpstreamApiError(
                status_code=400,
                code="CONTENT_BLOCKED",
                message=f"Output was withheld by model policy ({finish_reason}).",
                hint="Try summarizing in your own words or using a shorter excerpt.",
            )
        raise UpstreamApiError(
            status_code=502,
            code="EMPTY_RESPONSE",
            message="The model returned an empty response.",
            hint="Please retry the request.",
        )

    usage_meta = data.get("usageMetadata", {})
    usage = {}
    if isinstance(usage_meta, dict):
        if "promptTokenCount" in usage_meta:
            usage["inputTokens"] = usage_meta["promptTokenCount"]
        if "candidatesTokenCount" in usage_meta:
            usage["outputTokens"] = usage_meta["candidatesTokenCount"]
        if "totalTokenCount" in usage_meta:
            usage["totalTokens"] = usage_meta["totalTokenCount"]

    return {"text": text_output, "usage": usage}


def call_openai_compatible(
    api_key: str,
    model: str,
    base_url: str,
    prompt: PromptSpec,
) -> dict[str, Any]:
    """Call OpenAI or OpenAI-compatible Chat Completions endpoint."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt.system_instruction},
            {"role": "user", "content": prompt.user_prompt},
        ],
    }

    data = _http_json_request(
        url=url,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}"},
        body=payload,
    )

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise UpstreamApiError(
            status_code=502,
            code="EMPTY_RESPONSE",
            message="The provider returned no completion choices.",
            hint="Please retry or verify your model ID.",
        )

    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    raw_content = message.get("content", "")
    if isinstance(raw_content, list):
        text_output = "\n".join(
            block.get("text", "")
            for block in raw_content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    else:
        text_output = str(raw_content).strip()

    if not text_output:
        raise UpstreamApiError(
            status_code=502,
            code="EMPTY_RESPONSE",
            message="The model returned an empty response.",
            hint="Please retry the request.",
        )

    usage_meta = data.get("usage", {})
    usage = {}
    if isinstance(usage_meta, dict):
        if "prompt_tokens" in usage_meta:
            usage["inputTokens"] = usage_meta["prompt_tokens"]
        if "completion_tokens" in usage_meta:
            usage["outputTokens"] = usage_meta["completion_tokens"]
        if "total_tokens" in usage_meta:
            usage["totalTokens"] = usage_meta["total_tokens"]

    return {"text": text_output, "usage": usage}


def fetch_available_models(
    provider: str,
    api_key: str,
    base_url: str = "",
) -> list[dict[str, Any]]:
    """Verify the API key and fetch live models from the provider."""
    if provider == "gemini":
        data = _http_json_request(
            url=f"{GEMINI_BASE_URL}/models?pageSize=100",
            method="GET",
            headers={"x-goog-api-key": api_key},
            timeout=20,
        )
        raw_models = data.get("models", [])
        models = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            name = str(item.get("name", ""))
            model_id = name[len("models/") :] if name.startswith("models/") else name
            if not model_id or any(kw in model_id for kw in NON_TEXT_MODEL_KEYWORDS):
                continue
            display_name = str(item.get("displayName", model_id)).strip() or model_id
            models.append({"id": model_id, "label": f"{display_name} ({model_id})"})

        priority_order = {
            "gemini-3.5-flash-lite": 0,
            "gemini-3.1-flash-lite": 1,
            "gemini-3-flash-preview": 2,
            "gemini-3.8-flash": 3,
            "gemini-3.7-flash": 4,
            "gemini-3.6-flash": 5,
            "gemini-3.5-flash": 6,
            "gemini-3.1-pro-preview": 7,
            "gemini-4-hydrogen": 8,
            "gemini-4-neon": 9,
            "gemini-4-argon": 10,
            "gemini-4-carbon": 11,
        }
        models.sort(
            key=lambda m: (
                0 if m["id"] in priority_order else (1 if "gemini-4" in m["id"] or "gemini-3" in m["id"] else 2),
                priority_order.get(m["id"], 999),
                m["id"],
            )
        )
        return models or DEFAULT_MODELS["gemini"]

    # OpenAI / compatible
    target_base = (base_url or "https://api.openai.com/v1").rstrip("/")
    data = _http_json_request(
        url=f"{target_base}/models",
        method="GET",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=20,
    )
    raw_models = data.get("data", [])
    models = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id", "")).strip()
        if not model_id:
            continue
        if any(skip in model_id for skip in ("embedding", "whisper", "tts", "dall-e", "moderation")):
            continue
        models.append({"id": model_id, "label": model_id})

    models.sort(
        key=lambda m: (
            0 if m["id"].startswith("gpt-6") else (1 if m["id"].startswith("gpt-5") else 2),
            m["id"],
        )
    )
    return models or DEFAULT_MODELS["openai"]


class StudyForgeHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static assets and JSON API endpoints."""

    server_version = "StudyForgeAI/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Never log sensitive request bodies or keys; keep concise request logs.
        sys.stderr.write(f"[StudyForge] {self.address_string()} - {format % args}\n")

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(
        self,
        status_code: int,
        code: str,
        message: str,
        field: str | None = None,
        hint: str | None = None,
    ) -> None:
        error_obj: dict[str, Any] = {"code": code, "message": message}
        if field:
            error_obj["field"] = field
        if hint:
            error_obj["hint"] = hint
        self._send_json(status_code, {"ok": False, "error": error_obj})

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValidationError("Missing Content-Length header.")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header.") from exc

        if length <= 0:
            raise ValidationError("Request body cannot be empty.")
        if length > MAX_REQUEST_BYTES:
            raise ValidationError("Request payload is too large.")

        raw_bytes = self.rfile.read(length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Request body must be valid UTF-8 JSON.") from exc

        if not isinstance(parsed, dict):
            raise ValidationError("Request JSON must be an object.")
        return parsed

    def _serve_static(self, url_path: str) -> None:
        clean_path = url_path.split("?", 1)[0]
        if clean_path in ("/", ""):
            rel_path = "index.html"
        else:
            rel_path = clean_path.lstrip("/")

        target = (STATIC_DIR / rel_path).resolve()
        try:
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_error_json(403, "FORBIDDEN", "Access denied.")
            return

        if not target.is_file():
            self._send_error_json(404, "NOT_FOUND", "Resource not found.")
            return

        content_type, _ = mimetypes.guess_type(str(target))
        if not content_type:
            content_type = "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type = f"{content_type}; charset=utf-8"

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            env_keys = get_env_keys()
            self._send_json(
                200,
                {
                    "ok": True,
                    "defaultModels": DEFAULT_MODELS,
                    "envKeysPresent": {
                        "gemini": bool(env_keys["gemini"]),
                        "openai": bool(env_keys["openai"]),
                    },
                },
            )
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/models":
            self._handle_models()
        elif path == "/api/generate":
            self._handle_generate()
        else:
            self._send_error_json(404, "NOT_FOUND", "API endpoint not found.")

    def _handle_models(self) -> None:
        try:
            body = self._read_json_body()
            env_cfg = get_env_config()
            env_keys = {"gemini": env_cfg["GEMINI_API_KEY"], "openai": env_cfg["OPENAI_API_KEY"]}
            provider_raw = body.get("provider", "gemini")
            provider_key = (
                provider_raw.strip().lower() if isinstance(provider_raw, str) else "gemini"
            )
            base_url = body.get("baseUrl") or env_cfg["OPENAI_BASE_URL"]
            settings = validate_api_settings(
                provider=provider_raw,
                model=body.get("model") or "gemini-3.5-flash-lite",
                api_key=body.get("apiKey", ""),
                base_url=base_url,
                env_fallback_key=env_keys.get(provider_key, ""),
            )
            models = fetch_available_models(
                provider=settings["provider"],
                api_key=settings["api_key"],
                base_url=settings["base_url"],
            )
            self._send_json(
                200,
                {
                    "ok": True,
                    "provider": settings["provider"],
                    "models": models,
                },
            )
        except ValidationError as exc:
            self._send_error_json(
                400,
                "VALIDATION_ERROR",
                exc.message,
                field=exc.field,
                hint=exc.hint,
            )
        except UpstreamApiError as exc:
            self._send_error_json(
                exc.status_code,
                exc.code,
                exc.message,
                hint=exc.hint,
            )
        except Exception as exc:
            self._send_error_json(
                500,
                "INTERNAL_ERROR",
                "An unexpected server error occurred while fetching models.",
                hint=str(exc),
            )

    def _handle_generate(self) -> None:
        try:
            body = self._read_json_body()
            env_cfg = get_env_config()
            env_keys = {"gemini": env_cfg["GEMINI_API_KEY"], "openai": env_cfg["OPENAI_API_KEY"]}
            if not body.get("baseUrl") and env_cfg["OPENAI_BASE_URL"]:
                body = {**body, "baseUrl": env_cfg["OPENAI_BASE_URL"]}
            validated = validate_generation_payload(body, env_keys=env_keys)
            prompt = build_prompt(
                mode=validated["mode"],
                content=validated["content"],
                options=validated["options"],
                question_context=validated["question_context"],
            )

            used_model = validated["model"]
            fallback_from = ""

            if validated["provider"] == "gemini":
                auto_fallback = bool(body.get("autoFallback", True))
                try:
                    result = call_gemini(
                        api_key=validated["api_key"],
                        model=used_model,
                        prompt=prompt,
                    )
                except UpstreamApiError as first_err:
                    retryable_codes = (
                        "TIMEOUT",
                        "PROVIDER_UNAVAILABLE",
                        "RATE_LIMITED",
                        "MODEL_NOT_FOUND",
                    )
                    if not auto_fallback or first_err.code not in retryable_codes:
                        raise

                    result = None
                    last_err = first_err
                    for candidate in GEMINI_FALLBACK_MODELS:
                        if candidate == used_model:
                            continue
                        try:
                            result = call_gemini(
                                api_key=validated["api_key"],
                                model=candidate,
                                prompt=prompt,
                                timeout=20,
                            )
                            fallback_from = used_model
                            used_model = candidate
                            break
                        except UpstreamApiError as cand_err:
                            last_err = cand_err
                            if cand_err.code == "AUTH_FAILED":
                                raise cand_err
                    if result is None:
                        raise last_err
            else:
                result = call_openai_compatible(
                    api_key=validated["api_key"],
                    model=used_model,
                    base_url=validated["base_url"],
                    prompt=prompt,
                )

            quiz_data = None
            if prompt.expects_json:
                quiz_data = _extract_quiz_json(result["text"])

            self._send_json(
                200,
                {
                    "ok": True,
                    "mode": prompt.mode,
                    "modeLabel": prompt.mode_label,
                    "provider": validated["provider"],
                    "model": used_model,
                    "fallbackFrom": fallback_from,
                    "outputText": result["text"],
                    "quizData": quiz_data,
                    "usage": result.get("usage", {}),
                    "promptUsed": {
                        "systemInstruction": prompt.system_instruction,
                        "userPrompt": prompt.user_prompt,
                    },
                },
            )
        except ValidationError as exc:
            self._send_error_json(
                400,
                "VALIDATION_ERROR",
                exc.message,
                field=exc.field,
                hint=exc.hint,
            )
        except UpstreamApiError as exc:
            self._send_error_json(
                exc.status_code,
                exc.code,
                exc.message,
                hint=exc.hint,
            )
        except Exception as exc:
            self._send_error_json(
                500,
                "INTERNAL_ERROR",
                "An unexpected server error occurred while generating output.",
                hint=str(exc),
            )


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create the configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), StudyForgeHandler)


def main() -> None:
    cfg = get_env_config()
    host = cfg["HOST"] or "127.0.0.1"
    try:
        port = int(cfg["PORT"] or "8000")
    except ValueError:
        port = 8000

    try:
        server = create_server(host=host, port=port)
    except OSError as exc:
        sys.stderr.write(
            f"Could not start StudyForge AI on http://{host}:{port}: {exc}\n"
            "Try setting PORT=8080 in your .env file or terminal.\n"
        )
        sys.exit(1)

    env_keys = get_env_keys()
    print(f"StudyForge AI running at http://{host}:{port}", flush=True)
    if env_keys.get("gemini"):
        print("Loaded GEMINI_API_KEY from .env / environment.", flush=True)
    else:
        print("Tip: Add GEMINI_API_KEY in .env or paste it in the UI.", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down StudyForge AI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
