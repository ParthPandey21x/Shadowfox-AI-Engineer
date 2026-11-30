"""Streamlit AppTest UI smoke and workflow tests for doczee."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.config import AppConfig

_APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders_doczee_and_api_key_room_without_key() -> None:
    with patch(
        "src.config.load_config",
        return_value=AppConfig(api_key=None),
    ):
        at = AppTest.from_file(_APP_PATH, default_timeout=10).run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "doczee" in markdown_text
    assert "Add your Gemini API key to begin" in markdown_text


def test_app_loads_sample_kb_and_answers_grounded_question() -> None:
    def fake_embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", model=None):
        return [[0.8, 0.6, 0.0] for _ in texts]

    def fake_embed_query(self, query, model=None):
        return [0.8, 0.6, 0.0]

    def fake_generate_text(self, user_prompt, system_instruction=None, temperature=0.2):
        return "The static transfer switch isolates within 16 milliseconds [S1]."

    with (
        patch("src.config.load_config", return_value=AppConfig(api_key="AIzaTestKey1234")),
        patch("src.gemini_client.GeminiClient.embed_texts", new=fake_embed_texts),
        patch("src.gemini_client.GeminiClient.embed_query", new=fake_embed_query),
        patch("src.gemini_client.GeminiClient.generate_text", new=fake_generate_text),
    ):
        at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
        assert not at.exception

        # Load sample knowledge base from sidebar
        at.button(key="btn_load_sample_docs").click().run()
        assert not at.exception
        assert "doczee_corpus" in at.session_state

        # Submit a grounded question
        at.text_input(key="doczee_query_input").set_value(
            "How fast does the static transfer switch isolate?"
        )
        form_buttons = [b for b in at.button if b.label == "Ask doczee"]
        assert form_buttons
        form_buttons[0].click().run()

        assert not at.exception
        all_md = "\n".join(m.value for m in at.markdown)
        assert "16 milliseconds" in all_md
        assert "solar_microgrid_handbook.txt" in all_md


def test_app_rejects_empty_query_with_warning() -> None:
    def fake_embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", model=None):
        return [[1.0, 0.0] for _ in texts]

    with (
        patch("src.config.load_config", return_value=AppConfig(api_key="AIzaTestKey1234")),
        patch("src.gemini_client.GeminiClient.embed_texts", new=fake_embed_texts),
    ):
        at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
        at.button(key="btn_load_sample_docs").click().run()

        at.text_input(key="doczee_query_input").set_value("   ")
        form_buttons = [b for b in at.button if b.label == "Ask doczee"]
        form_buttons[0].click().run()

        assert not at.exception
        assert any("Please enter a question" in w.value for w in at.warning)
