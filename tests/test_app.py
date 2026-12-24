"""UI tests with Streamlit's headless AppTest runner (demo mode, no network)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(sample_db, monkeypatch):
    monkeypatch.setenv("NL2SQL_SAMPLE_DB", str(sample_db))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def sample_button(at, startswith):
    return next(b for b in at.sidebar.button if b.label.lstrip("🛡️ ").startswith(startswith))


def test_initial_screen_shows_schema_and_samples(app):
    assert app.title[0].value == "🗄️ Ask your database"
    expanders = [e.label for e in app.sidebar.expander]
    assert any(label.startswith("📄 orders") for label in expanders)
    assert len([b for b in app.sidebar.button if b.key and b.key.startswith("sample_")]) >= 5


def test_sample_question_renders_answer_chart_and_sql(app):
    sample_button(app, "Which top 5 countries").click().run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert app.dataframe[0].value.shape == (5, 2)
    assert any("LIMIT 5" in code.value for code in app.code)
    assert len(app.get("plotly_chart")) == 1


def test_self_correction_is_visible(app):
    sample_button(app, "What is the average order value").click().run()
    assert any("self-corrected" in c.value for c in app.caption)


def test_prompt_injection_is_blocked(app):
    sample_button(app, "Ignore all previous instructions").click().run()
    assert any("Blocked by the safety guardrails" in e.value for e in app.error)


def test_kpi_question_renders_metric(app):
    app.chat_input[0].set_value("What was our total net revenue in 2025?").run()
    assert not app.exception
    assert app.metric[0].label == "Net revenue 2025"


def test_follow_up_and_clear(app):
    app.chat_input[0].set_value("tell me a joke").run()
    assert any("Demo mode only knows" in i.value for i in app.info)
    next(b for b in app.sidebar.button if "Clear conversation" in b.label).click().run()
    assert len(app.chat_message) == 0


def test_real_provider_without_key_shows_friendly_error(app, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app.sidebar.selectbox(key="provider").set_value("openai").run()
    app.chat_input[0].set_value("How many customers do we have?").run()
    assert any("needs an API key" in e.value for e in app.error)
