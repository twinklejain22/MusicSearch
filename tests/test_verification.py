import json
import re
from src.agents.supervisor import Route
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from src.database.db import run_query_safe
from src.graph.workflow import build_graph
from src.agents.verification import lookup_customer, route_after_verify, verify_info


def _customer(cid=1):
    return json.loads(run_query_safe(
        "SELECT Email, Phone FROM Customer WHERE CustomerId = :c", {"c": cid}))[0]


# ---------- lookup_customer (pure DB logic, no LLM) ----------

def test_lookup_by_id():
    assert lookup_customer("5") == 5

def test_lookup_id_not_found():
    assert lookup_customer("99999") is None

def test_lookup_email_case_insensitive():
    assert lookup_customer(_customer()["Email"].upper()) == 1

def test_lookup_email_not_found():
    assert lookup_customer("nobody@nowhere.example") is None

def test_lookup_phone_digits_only():
    digits = re.sub(r"\D", "", _customer()["Phone"])
    assert lookup_customer(digits) == 1

def test_lookup_phone_original_format():
    assert lookup_customer(_customer()["Phone"]) == 1

def test_lookup_garbage_text():
    assert lookup_customer("hello there") is None

def test_lookup_empty_and_none():
    assert lookup_customer("") is None and lookup_customer(None) is None


# ---------- routing ----------

def test_route_verified():
    assert route_after_verify({"customer_id": "5"}) == "verified"

def test_route_unverified():
    assert route_after_verify({}) == "human_input"


# ---------- verify_info node (LLM extraction mocked) ----------

def test_verify_info_found_injects_system_message():
    state = {"messages": [HumanMessage(content="my id is 5")]}
    with patch("src.agents.verification._extract_identifier", return_value="5"):
        out = verify_info(state)
    assert out["customer_id"] == "5"
    assert isinstance(out["messages"][0], SystemMessage)
    assert "5" in out["messages"][0].content

def test_verify_info_not_found_sets_nothing():
    state = {"messages": [HumanMessage(content="my id is 99999")]}
    with patch("src.agents.verification._extract_identifier", return_value="99999"):
        out = verify_info(state)
    assert "customer_id" not in out

def test_verify_info_skips_when_already_verified():
    state = {"customer_id": "5", "messages": [HumanMessage(content="my id is 42")]}
    with patch("src.agents.verification._extract_identifier", side_effect=AssertionError):
        assert verify_info(state) == {}


# ---------- full interrupt/resume flow ----------

def test_interrupt_and_resume_flow():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "test-1"}}
    with patch("src.agents.verification._extract_identifier", side_effect=["", "99999", "5"]):
        graph.invoke({"messages": [HumanMessage(content="Hi, show my invoices")]}, cfg)
        assert graph.get_state(cfg).next == ("human_input",)

        graph.invoke(Command(resume="99999"), cfg)
        assert graph.get_state(cfg).next == ("human_input",)

        result = graph.invoke(Command(resume="my id is 5"), cfg)
    assert result["customer_id"] == "5"
    assert graph.get_state(cfg).next == ()