import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.llm import get_llm
from src.graph.state import State

log = logging.getLogger(__name__)

MEMORY_KEY = "user_memory"
RECENT_MESSAGES = 10


class UserProfile(BaseModel):
    customer_id: str = ""
    music_preferences: list[str] = Field(
        default_factory=list,
        description="Music preferences the customer explicitly stated: genres, "
                    "artists, or styles they like. Empty list if none.")


EXTRACT_PROMPT = """You extract a customer's EXPLICITLY STATED music preferences from a support conversation.

SAVE a preference only when the customer clearly says they like something, for example:
- "I love rock" -> rock
- "AC/DC is my favorite" -> AC/DC
- "I'm a big fan of jazz" -> jazz
- "I really enjoy Miles Davis" -> Miles Davis

DO NOT save anything from questions or requests, even if they mention a genre or artist:
- "Do you have rock?" -> nothing
- "Show me jazz albums" -> nothing
- "What albums does AC/DC have?" -> nothing

Also do not save: things only the assistant said, dislikes, or guesses. Use short names (a genre like "jazz", an artist as written like "AC/DC"). If there are no explicit preferences, return an empty list."""


def memory_namespace(customer_id) -> tuple:
    return ("memory_profile", str(customer_id))


def merge_preferences(existing: list[str], new: list[str]) -> list[str]:
    """Set-union merge. Keeps order, dedupes ignoring case, never removes anything."""
    merged = list(existing)
    seen = {p.lower() for p in merged}
    for p in new:
        if p.lower() not in seen:
            merged.append(p)
            seen.add(p.lower())
    return merged


def format_memory(prefs: list[str]) -> str:
    return "Music Preferences: " + ", ".join(prefs) if prefs else ""


def extract_preferences(messages) -> list[str]:
    lines = []
    for m in messages[-RECENT_MESSAGES:]:
        if isinstance(m, HumanMessage):
            lines.append(f"Customer: {m.content}")
        elif isinstance(m, AIMessage) and m.content:
            lines.append(f"Assistant: {m.content}")
    llm = get_llm().with_structured_output(UserProfile, method="function_calling")
    result = llm.invoke([SystemMessage(content=EXTRACT_PROMPT),
                         HumanMessage(content="\n".join(lines))])
    return [p.strip() for p in (result.music_preferences if result else []) if p.strip()]


def make_memory_nodes(store):
    """Build the two memory nodes bound to a store (InMemoryStore in this project)."""

    def load_memory(state: State) -> dict:
        cid = state.get("customer_id")
        if not cid:
            return {"loaded_memory": ""}
        item = store.get(memory_namespace(cid), MEMORY_KEY)
        prefs = item.value.get("music_preferences", []) if item else []
        return {"loaded_memory": format_memory(prefs)}

    def create_memory(state: State) -> dict:
        cid = state.get("customer_id")
        if not cid:
            return {}
        try:
            new = extract_preferences(state["messages"])
        except Exception:
            log.exception("Preference extraction failed")
            return {}
        if not new:
            return {}  # nothing new: never write, so existing data can't be lost
        ns = memory_namespace(cid)
        item = store.get(ns, MEMORY_KEY)
        existing = item.value.get("music_preferences", []) if item else []
        merged = merge_preferences(existing, new)
        if merged == existing:
            return {}
        store.put(ns, MEMORY_KEY,
                  UserProfile(customer_id=str(cid), music_preferences=merged).model_dump())
        log.info("Saved preferences for customer %s: %s", cid, merged)
        return {}

    return load_memory, create_memory