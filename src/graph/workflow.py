from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from src.agents.memory import make_memory_nodes
from src.graph.state import State
from src.agents.supervisor import (invoice_node, music_node, respond_node,
                        route_after_invoice, route_after_supervisor, supervisor_node)
from src.agents.verification import human_input, route_after_verify, verify_info


def build_graph(checkpointer=None, store=None):
    store = store if store is not None else InMemoryStore()
    load_memory, create_memory = make_memory_nodes(store)

    g = StateGraph(State)
    g.add_node("verify_info", verify_info)
    g.add_node("human_input", human_input)
    g.add_node("load_memory", load_memory)
    g.add_node("supervisor", supervisor_node)
    g.add_node("invoice_agent", invoice_node)
    g.add_node("music_agent", music_node)
    g.add_node("respond", respond_node)
    g.add_node("create_memory", create_memory)

    g.add_edge(START, "verify_info")
    g.add_conditional_edges("verify_info", route_after_verify,
                            {"verified": "load_memory", "human_input": "human_input"})
    g.add_edge("human_input", "verify_info")
    g.add_edge("load_memory", "supervisor")
    g.add_conditional_edges("supervisor", route_after_supervisor,
                            {"invoice": "invoice_agent", "music": "music_agent",
                             "respond": "respond"})
    g.add_conditional_edges("invoice_agent", route_after_invoice,
                            {"music": "music_agent", "respond": "respond"})
    g.add_edge("music_agent", "respond")
    g.add_edge("respond", "create_memory")
    g.add_edge("create_memory", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())