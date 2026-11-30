"""Unit and integration tests for StudyForge AI."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as app_module  # noqa: E402
from prompts import (  # noqa: E402
    MAX_INPUT_CHARS,
    ValidationError,
    build_prompt,
    validate_api_settings,
    validate_generation_payload,
)


class PromptAndValidationTests(unittest.TestCase):
    """Test input validation rules and structured prompt builders."""

    def test_rejects_missing_api_key(self):
        with self.assertRaises(ValidationError) as ctx:
            validate_api_settings("gemini", "gemini-4-hydrogen", "")
        self.assertEqual(ctx.exception.field, "apiKey")

    def test_accepts_env_fallback_api_key(self):
        settings = validate_api_settings(
            "gemini",
            "models/gemini-4-hydrogen",
            "",
            env_fallback_key="AIzaSyDummyKey12345",
        )
        self.assertEqual(settings["model"], "gemini-4-hydrogen")
        self.assertEqual(settings["api_key"], "AIzaSyDummyKey12345")

    def test_rejects_unsafe_model_id(self):
        with self.assertRaises(ValidationError) as ctx:
            validate_api_settings("gemini", "../evil?key=1", "AIzaSyDummyKey12345")
        self.assertEqual(ctx.exception.field, "model")

    def test_rejects_invalid_openai_base_url(self):
        with self.assertRaises(ValidationError) as ctx:
            validate_api_settings(
                "openai",
                "gpt-6.2-sol",
                "sk-dummy-key-12345",
                base_url="ftp://bad.example.com",
            )
        self.assertEqual(ctx.exception.field, "baseUrl")

    def test_rejects_empty_and_too_short_content(self):
        base_payload = {
            "mode": "summarize",
            "provider": "gemini",
            "model": "gemini-4-hydrogen",
            "apiKey": "AIzaSyDummyKey12345",
            "content": "   ",
        }
        with self.assertRaises(ValidationError):
            validate_generation_payload(base_payload)

        base_payload["content"] = "Too short"
        with self.assertRaises(ValidationError):
            validate_generation_payload(base_payload)

    def test_allows_short_topic_in_explain_mode(self):
        validated = validate_generation_payload(
            {
                "mode": "explain",
                "provider": "gemini",
                "model": "gemini-4-hydrogen",
                "apiKey": "AIzaSyDummyKey12345",
                "content": "ATP",
                "options": {"level": "eli5"},
            }
        )
        self.assertEqual(validated["content"], "ATP")
        self.assertEqual(validated["options"]["level"], "eli5")

    def test_rejects_oversized_content(self):
        with self.assertRaises(ValidationError):
            validate_generation_payload(
                {
                    "mode": "explain",
                    "provider": "gemini",
                    "model": "gemini-4-hydrogen",
                    "apiKey": "AIzaSyDummyKey12345",
                    "content": "x" * (MAX_INPUT_CHARS + 1),
                }
            )

    def test_clamps_quiz_question_count(self):
        validated = validate_generation_payload(
            {
                "mode": "quiz",
                "provider": "gemini",
                "model": "gemini-4-hydrogen",
                "apiKey": "AIzaSyDummyKey12345",
                "content": "Mitochondria generate ATP through oxidative phosphorylation.",
                "options": {"count": 99, "questionType": "mixed", "difficulty": "exam"},
            }
        )
        self.assertEqual(validated["options"]["count"], 10)

    def test_build_prompt_delimiters_and_modes(self):
        for mode in ("summarize", "quiz", "improve", "explain"):
            spec = build_prompt(
                mode=mode,
                content="Sample academic study content for testing.",
                options={"style": "cornell", "count": 4, "goal": "clarity", "level": "university"},
                question_context="What is photosynthesis?",
            )
            self.assertTrue(spec.system_instruction)
            self.assertIn("Sample academic study content for testing.", spec.user_prompt)
            self.assertEqual(spec.expects_json, mode == "quiz")


class ProviderAndErrorHandlingTests(unittest.TestCase):
    """Test Gemini/OpenAI response parsing, quiz extraction, and error mapping."""

    def test_extract_quiz_json_strips_markdown_fence(self):
        raw = """```json
        {
          "title": "TLS Basics",
          "questions": [
            {
              "id": 1,
              "type": "mcq",
              "question": "Which port does HTTPS use by default?",
              "options": ["21", "80", "443", "8080"],
              "answer": "443",
              "explanation": "HTTPS defaults to TCP port 443."
            }
          ]
        }
        ```"""
        parsed = app_module._extract_quiz_json(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["title"], "TLS Basics")
        self.assertEqual(len(parsed["questions"]), 1)
        self.assertEqual(parsed["questions"][0]["answer"], "443")

    def test_extract_quiz_json_returns_none_for_plain_text(self):
        self.assertIsNone(app_module._extract_quiz_json("Here are some plain text questions."))

    def test_map_http_error_classifications(self):
        err_401 = app_module._map_http_error(401, '{"error":{"message":"API key not valid"}}')
        self.assertEqual(err_401.code, "AUTH_FAILED")
        self.assertIn("API key not valid", err_401.hint)

        err_429 = app_module._map_http_error(429, '{"error":{"message":"Quota exceeded"}}')
        self.assertEqual(err_429.code, "RATE_LIMITED")

        err_404 = app_module._map_http_error(404, '{"error":{"message":"Model missing"}}')
        self.assertEqual(err_404.code, "MODEL_NOT_FOUND")

        err_503 = app_module._map_http_error(503, "Service unavailable")
        self.assertEqual(err_503.code, "PROVIDER_UNAVAILABLE")

    def test_call_gemini_skips_thought_parts_and_extracts_usage(self):
        fake_response = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "Internal reasoning", "thought": True},
                            {"text": "### Core Overview\nClear final output."},
                        ]
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 25,
                "totalTokenCount": 75,
            },
        }
        prompt = build_prompt("explain", "OSI model", {"level": "intro"})
        with patch.object(app_module, "_http_json_request", return_value=fake_response) as mock_req:
            result = app_module.call_gemini("AIzaSyDummyKey12345", "gemini-4-hydrogen", prompt)
        self.assertEqual(result["text"], "### Core Overview\nClear final output.")
        self.assertEqual(result["usage"]["totalTokens"], 75)
        self.assertIn("gemini-4-hydrogen:generateContent", mock_req.call_args.kwargs["url"])

    def test_call_gemini_handles_safety_block(self):
        fake_response = {"promptFeedback": {"blockReason": "SAFETY"}}
        prompt = build_prompt("explain", "Test topic", {"level": "intro"})
        with patch.object(app_module, "_http_json_request", return_value=fake_response):
            with self.assertRaises(app_module.UpstreamApiError) as ctx:
                app_module.call_gemini("AIzaSyDummyKey12345", "gemini-4-hydrogen", prompt)
        self.assertEqual(ctx.exception.code, "CONTENT_BLOCKED")

    def test_http_json_request_handles_http_error(self):
        err_stream = BytesIO(b'{"error":{"message":"Invalid API key provided"}}')
        http_err = urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=err_stream,
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(app_module.UpstreamApiError) as ctx:
                app_module._http_json_request("https://api.openai.com/v1/chat/completions")
        self.assertEqual(ctx.exception.code, "AUTH_FAILED")


class LiveServerIntegrationTests(unittest.TestCase):
    """Spin up the real StudyForge HTTP server on an ephemeral port and test endpoints."""

    @classmethod
    def setUpClass(cls):
        cls.server = app_module.create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _request(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")

    def test_serves_static_ui_files(self):
        for path, expected_snippet in [
            ("/", "StudyForge AI"),
            ("/styles.css", "--bg-canvas"),
            ("/app.js", "MODE_CONFIG"),
        ]:
            status, body = self._request("GET", path)
            self.assertEqual(status, 200)
            self.assertIn(expected_snippet, body)

    def test_health_endpoint(self):
        status, body = self._request("GET", "/api/health")
        self.assertEqual(status, 200)
        parsed = json.loads(body)
        self.assertTrue(parsed["ok"])
        self.assertIn("gemini-4-hydrogen", [m["id"] for m in parsed["defaultModels"]["gemini"]])

    def test_generate_validation_error_returns_400(self):
        status, body = self._request(
            "POST",
            "/api/generate",
            {
                "mode": "summarize",
                "provider": "gemini",
                "model": "gemini-4-hydrogen",
                "apiKey": "AIzaSyDummyKey12345",
                "content": "",
            },
        )
        self.assertEqual(status, 400)
        parsed = json.loads(body)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["error"]["code"], "VALIDATION_ERROR")

    def test_generate_quiz_end_to_end_with_mocked_gemini(self):
        mocked_quiz_json = json.dumps(
            {
                "title": "Photosynthesis Quiz",
                "questions": [
                    {
                        "id": 1,
                        "type": "mcq",
                        "question": "Where do light-dependent reactions occur?",
                        "options": ["Stroma", "Thylakoid membrane", "Cytoplasm", "Nucleus"],
                        "answer": "Thylakoid membrane",
                        "explanation": "Chlorophyll in thylakoid membranes captures light energy.",
                    }
                ],
            }
        )
        with patch.object(
            app_module,
            "call_gemini",
            return_value={"text": mocked_quiz_json, "usage": {"totalTokens": 120}},
        ):
            status, body = self._request(
                "POST",
                "/api/generate",
                {
                    "mode": "quiz",
                    "provider": "gemini",
                    "model": "gemini-4-hydrogen",
                    "apiKey": "AIzaSyDummyKey12345",
                    "content": "Photosynthesis uses light energy in thylakoid membranes to produce ATP and NADPH.",
                    "options": {"questionType": "mcq", "difficulty": "beginner", "count": 3},
                },
            )
        self.assertEqual(status, 200)
        parsed = json.loads(body)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["quizData"]["title"], "Photosynthesis Quiz")
        self.assertEqual(parsed["usage"]["totalTokens"], 120)
        self.assertIn("systemInstruction", parsed["promptUsed"])

    def test_dotenv_parsing_and_env_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv_file = Path(tmpdir) / ".env"
            dotenv_file.write_text(
                '# comment\n'
                'GEMINI_API_KEY="AIzaSyFromDotenv123"\n'
                "export OPENAI_API_KEY='sk-from-dotenv-123'\n"
                "PORT=9090 # inline comment\n",
                encoding="utf-8",
            )
            parsed = app_module.parse_dotenv(dotenv_file)
            self.assertEqual(parsed["GEMINI_API_KEY"], "AIzaSyFromDotenv123")
            self.assertEqual(parsed["OPENAI_API_KEY"], "sk-from-dotenv-123")
            self.assertEqual(parsed["PORT"], "9090")

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                cfg = app_module.get_env_config(dotenv_file)
                self.assertEqual(cfg["GEMINI_API_KEY"], "AIzaSyFromDotenv123")
                self.assertEqual(cfg["PORT"], "9090")

    def test_auto_fallback_when_primary_model_times_out(self):
        def fake_call_gemini(api_key, model, prompt, timeout=30):
            if model == "gemini-4-hydrogen":
                raise app_module.UpstreamApiError(504, "TIMEOUT", "Timed out")
            return {"text": "### Core Overview\nFallback worked.", "usage": {"totalTokens": 50}}

        with patch.object(app_module, "call_gemini", side_effect=fake_call_gemini):
            status, body = self._request(
                "POST",
                "/api/generate",
                {
                    "mode": "explain",
                    "provider": "gemini",
                    "model": "gemini-4-hydrogen",
                    "apiKey": "AIzaSyDummyKey12345",
                    "autoFallback": True,
                    "content": "Recursion",
                    "options": {"level": "intro"},
                },
            )
        self.assertEqual(status, 200)
        parsed = json.loads(body)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["model"], "gemini-3.5-flash-lite")
        self.assertEqual(parsed["fallbackFrom"], "gemini-4-hydrogen")

    def test_fetch_available_models_filters_non_text_models(self):
        mocked_api = {
            "models": [
                {"name": "models/gemini-3.5-flash-lite", "displayName": "Gemini 3.5 Flash Lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3-pro-image", "displayName": "Gemini 3 Pro Image", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/lyria-3.5", "displayName": "Lyria 3.5", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-hydrogen", "displayName": "Gemini 4 Hydrogen", "supportedGenerationMethods": ["generateContent"]},
            ]
        }
        with patch.object(app_module, "_http_json_request", return_value=mocked_api):
            models = app_module.fetch_available_models("gemini", "AIzaSyDummyKey12345")
        ids = [m["id"] for m in models]
        self.assertEqual(ids, ["gemini-3.5-flash-lite", "gemini-4-hydrogen"])


if __name__ == "__main__":
    unittest.main()
