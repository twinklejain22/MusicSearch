import json
import logging
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.llm import get_llm
from src.agents.prompts import INVOICE_PROMPT, MUSIC_PROMPT
from src.tools.store_tools import INVOICE_TOOLS, MUSIC_TOOLS

log = logging.getLogger(__name__)

RECURSION_LIMIT = 12


# ---------- Music agent: hand-built ReAct loop ----------

class MusicState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    loaded_memory: str


def build_music_agent():
    llm = get_llm().bind_tools(MUSIC_TOOLS)
    tools_by_name = {t.name: t for t in MUSIC_TOOLS}

    def assistant(state: MusicState) -> dict:
        prompt = MUSIC_PROMPT
        if state.get("loaded_memory"):
            prompt += ("\n\nSaved customer preferences (use only to personalize; "
                       f"still recommend only what tools return): {state['loaded_memory']}")
        response = llm.invoke([SystemMessage(content=prompt)] + state["messages"])
        return {"messages": [response]}

    def tool_node(state: MusicState) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            try:
                out = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                log.exception("Tool %s failed", call["name"])
                out = json.dumps({"error": str(e)})
            results.append(ToolMessage(content=out, tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    def should_continue(state: MusicState) -> str:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    g = StateGraph(MusicState)
    g.add_node("assistant", assistant)
    g.add_node("tools", tool_node)
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "assistant")
    return g.compile()


# ---------- Invoice agent: prebuilt ReAct agent ----------

def build_invoice_agent():
    return create_agent(
        model=get_llm(),
        tools=INVOICE_TOOLS,
        system_prompt=INVOICE_PROMPT,
        name="invoice_agent",
    )


# ---------- lazy singletons + simple runners ----------

_music_agent = None
_invoice_agent = None


def _final_text(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and isinstance(m.content, str) \
                and m.content.strip() and not m.tool_calls:
            return m.content
    return ""


def run_music_agent(messages, loaded_memory: str = "") -> str:
    global _music_agent
    if _music_agent is None:
        _music_agent = build_music_agent()
    result = _music_agent.invoke(
        {"messages": messages, "loaded_memory": loaded_memory},
        {"recursion_limit": RECURSION_LIMIT})
    return _final_text(result["messages"])


def run_invoice_agent(messages) -> str:
    global _invoice_agent
    if _invoice_agent is None:
        _invoice_agent = build_invoice_agent()
    result = _invoice_agent.invoke(
        {"messages": messages}, {"recursion_limit": RECURSION_LIMIT})
    return _final_text(result["messages"])