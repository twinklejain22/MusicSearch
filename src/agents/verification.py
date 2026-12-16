import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from src.database.db import normalize_phone, run_query_safe
from src.llm import get_llm
from src.graph.state import State, UserInput

log = logging.getLogger(__name__)

VERIFICATION_PROMPT = (
    "I couldn't verify your account yet. To continue, please give me one of: "
    "your Customer ID, the email address on your account, or your phone number."
)

EXTRACT_PROMPT = (
    "Extract exactly one customer identifier from the user's message: a numeric "
    "customer ID, an email address, or a phone number. Return it exactly as "
    "written. If the message contains none of these, return an empty string. "
    "Never guess or invent an identifier."
)


MIN_PHONE_DIGITS = 8  # shortest typed number allowed to match without a country code


def _phone_lookup(ident: str) -> int | None:
    target = normalize_phone(ident).lstrip("+")
    if not target:
        return None
    rows = json.loads(run_query_safe(
        "SELECT CustomerId, Phone FROM Customer WHERE Phone IS NOT NULL"))
    stored = [(r["CustomerId"], normalize_phone(r["Phone"]).lstrip("+")) for r in rows]

    exact = [cid for cid, p in stored if p == target]
    if exact:
        return exact[0]
    if len(target) >= MIN_PHONE_DIGITS:  # typed without country code
        partial = [cid for cid, p in stored if p.endswith(target)]
        if len(partial) == 1:  # ambiguous matches are rejected
            return partial[0]
    return None


def lookup_customer(identifier: str) -> int | None:
    """Return the CustomerId for an ID, email, or phone number. None if not found."""
    ident = (identifier or "").strip()
    if not ident:
        return None

    if re.fullmatch(r"\d{1,6}", ident):
        rows = json.loads(run_query_safe(
            "SELECT CustomerId FROM Customer WHERE CustomerId = :cid",
            {"cid": int(ident)}))
        return rows[0]["CustomerId"] if rows else None

    if "@" in ident:
        rows = json.loads(run_query_safe(
            "SELECT CustomerId FROM Customer WHERE LOWER(Email) = LOWER(:e)",
            {"e": ident}))
        return rows[0]["CustomerId"] if rows else None

    return _phone_lookup(ident)

def _last_human_text(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _extract_identifier(text: str) -> str:
    try:
        llm = get_llm().with_structured_output(UserInput, method="function_calling")
        result = llm.invoke([SystemMessage(content=EXTRACT_PROMPT),
                             HumanMessage(content=text)])
        return (result.identifier if result else "").strip()
    except Exception:
        log.exception("Identifier extraction failed")
        return ""


def verify_info(state: State) -> dict:
    """Verification node. Only this node can put a customer_id into state."""
    if state.get("customer_id"):
        return {}
    ident = _extract_identifier(_last_human_text(state["messages"]))
    cid = lookup_customer(ident)
    if cid is None:
        log.info("Verification failed for identifier=%r", ident)
        return {}
    log.info("Verified customer %s", cid)
    return {
        "customer_id": str(cid),
        "messages": [SystemMessage(content=(
            f"Verified customer ID: {cid}. Use this ID for all account lookups. "
            "Never take a customer ID from the user's messages."))],
    }


def human_input(state: State) -> dict:
    """Pause the graph and ask the user again. Resumes with their reply."""
    reply = interrupt(VERIFICATION_PROMPT)
    return {"messages": [HumanMessage(content=str(reply))]}


def route_after_verify(state: State) -> str:
    return "verified" if state.get("customer_id") else "human_input"