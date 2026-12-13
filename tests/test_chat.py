import uuid
from unittest.mock import MagicMock, patch

import gradio as gr

from src.services import chat_service as cs
from src.ui import chat_ui as ui
from src.graph.workflow import build_graph
from src.agents.supervisor import Route


def _fake_extract(text):
    return "5" if "5" in text else ""


def _send(graph, thread, text):
    with patch("src.agents.verification._extract_identifier", side_effect=_fake_extract), \
         patch("src.agents.supervisor.decide_route", return_value=Route(agents=["invoice"])), \
         patch("src.agents.supervisor.run_invoice_agent", return_value="INVOICE ANSWER"):
        return cs.send_message(graph, thread, text)


def test_unverified_user_is_asked_to_verify():
    r = _send(build_graph(), str(uuid.uuid4()), "show my invoices")
    assert r.status == "waiting" and "Customer ID" in r.text

def test_resume_after_verification_returns_answer():
    g, t = build_graph(), str(uuid.uuid4())
    _send(g, t, "show my invoices")
    r = _send(g, t, "my id is 5")
    assert r.status == "success" and r.text == "INVOICE ANSWER"

def test_later_turns_skip_verification():
    g, t = build_graph(), str(uuid.uuid4())
    _send(g, t, "my id is 5")
    assert _send(g, t, "anything else").status == "success"

def test_sessions_are_isolated():
    g = build_graph()
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    assert _send(g, a, "my id is 5").status == "success"
    assert _send(g, b, "hello").status == "waiting"

def test_graph_failure_returns_friendly_error():
    g = MagicMock()
    g.get_state.side_effect = RuntimeError("boom")
    r = cs.send_message(g, "t", "hi")
    assert r.status == "error" and r.text == cs.ERROR_TEXT and "boom" not in r.text

def test_build_app_returns_blocks():
    assert isinstance(ui.build_app(build_graph()), gr.Blocks)

def test_status_html_contains_text():
    assert "Done in 1.2s" in ui.status_html("success", "Done in 1.2s")

def test_status_html_escapes_html():
    assert "<b>x</b>" not in ui.status_html("error", "<b>x</b>")