import logging
import time
from dataclasses import dataclass

from langchain_core.messages import HumanMessage
from langgraph.types import Command

log = logging.getLogger(__name__)

ERROR_TEXT = "Sorry, something went wrong. Please try again."


@dataclass
class ChatReply:
    text: str
    status: str      # "success" | "waiting" | "error"
    seconds: float


def send_message(graph, thread_id: str, message: str) -> ChatReply:
    """Run one chat turn. Resumes the graph if it is waiting for verification."""
    start = time.time()
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        if graph.get_state(cfg).next:
            graph.invoke(Command(resume=message), cfg)
        else:
            graph.invoke({"messages": [HumanMessage(content=message)]}, cfg)

        snap = graph.get_state(cfg)
        if snap.next:
            text, status = str(snap.tasks[0].interrupts[0].value), "waiting"
        else:
            text, status = str(snap.values["messages"][-1].content), "success"
    except Exception:
        log.exception("Chat turn failed (thread=%s)", thread_id)
        text, status = ERROR_TEXT, "error"
    return ChatReply(text=text, status=status, seconds=time.time() - start)