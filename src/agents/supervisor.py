import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.sub_agents import run_invoice_agent, run_music_agent
from src.llm import get_llm
from src.agents.prompts import SUPERVISOR_PROMPT
from src.graph.state import State

log = logging.getLogger(__name__)

FALLBACK_REPLY = ("I can help with music catalog questions and your invoices and "
                  "purchases. What would you like to know?")
ERROR_REPLY = "Sorry, I ran into a problem. Please try again."
INVOICE_FAILED = "Sorry, I couldn't retrieve your invoice information right now."
MUSIC_FAILED = "Sorry, I couldn't search the music catalog right now."


class Route(BaseModel):
    agents: list[Literal["invoice", "music"]] = Field(
        default_factory=list,
        description="Agents to run. Empty for off-topic, greetings, or thanks.")
    reply: str = Field(
        default="",
        description="Direct reply, used ONLY when agents is empty.")


def decide_route(messages) -> Route:
    convo = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))][-10:]
    try:
        llm = get_llm().with_structured_output(Route, method="function_calling")
        return llm.invoke([SystemMessage(content=SUPERVISOR_PROMPT)] + convo)
    except Exception:
        log.exception("Supervisor routing failed")
        return Route(agents=[], reply=ERROR_REPLY)

def supervisor_node(state: State) -> dict:
    route = decide_route(state["messages"])
    plan = [a for a in ("invoice", "music") if a in route.agents]  # invoice always first
    log.info("Supervisor plan=%s", plan)
    if plan:
        return {"plan": plan, "answers": []}
    return {"plan": [], "answers": [route.reply.strip() or FALLBACK_REPLY]}


def invoice_node(state: State) -> dict:
    try:
        text = run_invoice_agent(state["messages"])
    except Exception:
        log.exception("Invoice agent failed")
        text = INVOICE_FAILED
    return {"answers": [*state.get("answers", []), text]}


def music_node(state: State) -> dict:
    try:
        text = run_music_agent(state["messages"], state.get("loaded_memory", ""))
    except Exception:
        log.exception("Music agent failed")
        text = MUSIC_FAILED
    return {"answers": [*state.get("answers", []), text]}


def respond_node(state: State) -> dict:
    text = "\n\n".join(a for a in state.get("answers", []) if a) or FALLBACK_REPLY
    return {"messages": [AIMessage(content=text)], "plan": [], "answers": []}


def route_after_supervisor(state: State) -> str:
    plan = state.get("plan", [])
    if "invoice" in plan:
        return "invoice"
    if "music" in plan:
        return "music"
    return "respond"


def route_after_invoice(state: State) -> str:
    return "music" if "music" in state.get("plan", []) else "respond"