import uuid
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from src.agents import supervisor as sup
from src.graph.workflow import build_graph
from src.agents.prompts import GROUNDING_RULES, INVOICE_PROMPT, MUSIC_PROMPT, SUPERVISOR_PROMPT
from src.agents.supervisor import Route


def _state(**kw):
    return {"messages": [HumanMessage(content="x")], **kw}


# ---------- supervisor_node ----------

def test_plan_puts_invoice_before_music():
    with patch("src.agents.supervisor.decide_route", return_value=Route(agents=["music", "invoice"])):
        assert sup.supervisor_node(_state())["plan"] == ["invoice", "music"]

def test_off_topic_has_empty_plan_and_reply():
    r = Route(agents=[], reply="I can only help with music store questions.")
    with patch("src.agents.supervisor.decide_route", return_value=r):
        out = sup.supervisor_node(_state())
    assert out["plan"] == [] and out["answers"] == [r.reply]

def test_empty_reply_gets_fallback():
    with patch("src.agents.supervisor.decide_route", return_value=Route(agents=[], reply="")):
        assert sup.supervisor_node(_state())["answers"] == [sup.FALLBACK_REPLY]


# ---------- routing functions ----------

def test_route_supervisor_invoice_first():
    assert sup.route_after_supervisor({"plan": ["invoice", "music"]}) == "invoice"

def test_route_supervisor_music_only():
    assert sup.route_after_supervisor({"plan": ["music"]}) == "music"

def test_route_supervisor_empty_plan_responds():
    assert sup.route_after_supervisor({"plan": []}) == "respond"

def test_route_after_invoice_goes_to_music_when_planned():
    assert sup.route_after_invoice({"plan": ["invoice", "music"]}) == "music"

def test_route_after_invoice_responds_when_alone():
    assert sup.route_after_invoice({"plan": ["invoice"]}) == "respond"


# ---------- agent nodes ----------

def test_invoice_node_appends_answer():
    with patch("src.agents.supervisor.run_invoice_agent", return_value="INV"):
        assert sup.invoice_node(_state(answers=[]))["answers"] == ["INV"]

def test_music_node_appends_after_existing_answer():
    with patch("src.agents.supervisor.run_music_agent", return_value="MUS"):
        assert sup.music_node(_state(answers=["INV"]))["answers"] == ["INV", "MUS"]

def test_invoice_failure_is_isolated():
    with patch("src.agents.supervisor.run_invoice_agent", side_effect=Exception("boom")):
        out = sup.invoice_node(_state(answers=[]))
    assert out["answers"] == [sup.INVOICE_FAILED]

def test_music_failure_is_isolated():
    with patch("src.agents.supervisor.run_music_agent", side_effect=Exception("boom")):
        out = sup.music_node(_state(answers=[]))
    assert out["answers"] == [sup.MUSIC_FAILED]

def test_respond_joins_answers_with_blank_line():
    out = sup.respond_node({"answers": ["A", "B"]})
    assert out["messages"][0].content == "A\n\nB" and out["plan"] == []

def test_respond_with_no_answers_uses_fallback():
    assert sup.respond_node({"answers": []})["messages"][0].content == sup.FALLBACK_REPLY


# ---------- full graph, verified user, agents mocked ----------

def _run(route, calls=None):
    calls = calls if calls is not None else []
    with patch("src.agents.verification._extract_identifier", return_value="5"), \
         patch("src.agents.supervisor.decide_route", return_value=route), \
         patch("src.agents.supervisor.run_invoice_agent",
               side_effect=lambda *a, **k: calls.append("invoice") or "INVOICE ANSWER") as inv, \
         patch("src.agents.supervisor.run_music_agent",
               side_effect=lambda *a, **k: calls.append("music") or "MUSIC ANSWER") as mus:
        graph = build_graph()
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke({"messages": [HumanMessage(content="my id is 5")]}, cfg)
    return result, inv, mus

def test_graph_music_only():
    result, inv, mus = _run(Route(agents=["music"]))
    assert result["messages"][-1].content == "MUSIC ANSWER"
    inv.assert_not_called()

def test_graph_invoice_only():
    result, inv, mus = _run(Route(agents=["invoice"]))
    assert result["messages"][-1].content == "INVOICE ANSWER"
    mus.assert_not_called()

def test_graph_mixed_runs_invoice_then_music():
    calls = []
    result, inv, mus = _run(Route(agents=["music", "invoice"]), calls)
    assert calls == ["invoice", "music"]
    assert result["messages"][-1].content == "INVOICE ANSWER\n\nMUSIC ANSWER"

def test_graph_off_topic_calls_no_agent():
    r = Route(agents=[], reply="Only music store questions, please.")
    result, inv, mus = _run(r)
    assert result["messages"][-1].content == r.reply
    inv.assert_not_called()
    mus.assert_not_called()


# ---------- prompts ----------

def test_grounding_rules_cover_all_six_rules():
    for key in ["Tool-only", "Exact quoting", "Honest failures",
                "Scope boundaries", "No memory-based", "Truncation"]:
        assert key in GROUNDING_RULES

def test_music_and_invoice_prompts_include_grounding_rules():
    assert GROUNDING_RULES in MUSIC_PROMPT and GROUNDING_RULES in INVOICE_PROMPT

def test_invoice_prompt_uses_verified_id_from_system_message():
    assert "Verified customer ID" in INVOICE_PROMPT
    assert "NEVER use a customer ID typed" in INVOICE_PROMPT

def test_supervisor_prompt_rejects_off_topic_and_never_adds_info():
    p = SUPERVISOR_PROMPT.lower()
    assert "off-topic" in p and "never answer data questions" in p