import uuid
from unittest.mock import patch

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from src.agents import memory as mem
from src.graph.workflow import build_graph
from src.agents.supervisor import Route


def _nodes():
    store = InMemoryStore()
    load, create = mem.make_memory_nodes(store)
    return store, load, create


def _state(cid="5", text="x"):
    return {"customer_id": cid, "messages": [HumanMessage(content=text)]}


def _put(store, prefs, cid="5"):
    store.put(mem.memory_namespace(cid), "user_memory",
              {"customer_id": cid, "music_preferences": prefs})


def _saved(store, cid="5"):
    item = store.get(mem.memory_namespace(cid), "user_memory")
    return item.value["music_preferences"] if item else None


# ---------- merge ----------

def test_merge_adds_new_preferences():
    assert mem.merge_preferences(["rock"], ["jazz"]) == ["rock", "jazz"]

def test_merge_never_removes_existing():
    assert "rock" in mem.merge_preferences(["rock", "AC/DC"], ["jazz"])

def test_merge_dedupes_case_insensitively():
    assert mem.merge_preferences(["Jazz"], ["jazz", "JAZZ"]) == ["Jazz"]

def test_merge_empty_new_keeps_existing():
    assert mem.merge_preferences(["rock"], []) == ["rock"]

def test_merge_preserves_order():
    assert mem.merge_preferences(["a", "b"], ["c", "a", "d"]) == ["a", "b", "c", "d"]


# ---------- format ----------

def test_format_memory_empty():
    assert mem.format_memory([]) == ""

def test_format_memory_lists_preferences():
    assert mem.format_memory(["rock", "AC/DC"]) == "Music Preferences: rock, AC/DC"


# ---------- create_memory ----------

def test_saves_explicit_preference():
    store, _, create = _nodes()
    with patch("src.agents.memory.extract_preferences", return_value=["jazz"]):
        create(_state(text="I love jazz"))
    assert _saved(store) == ["jazz"]

def test_question_is_not_saved():
    store, _, create = _nodes()
    with patch("src.agents.memory.extract_preferences", return_value=[]):
        create(_state(text="Do you have jazz?"))
    assert _saved(store) is None

def test_new_preferences_merge_with_existing():
    store, _, create = _nodes()
    _put(store, ["rock"])
    with patch("src.agents.memory.extract_preferences", return_value=["jazz"]):
        create(_state())
    assert _saved(store) == ["rock", "jazz"]

class SpyStore:
    """Wraps a store and records every put() call."""
    def __init__(self, inner):
        self.inner = inner
        self.puts = []

    def get(self, *a, **k):
        return self.inner.get(*a, **k)

    def put(self, *a, **k):
        self.puts.append(a)
        return self.inner.put(*a, **k)


def test_empty_extraction_does_not_write():
    store = InMemoryStore()
    _put(store, ["rock"])
    spy = SpyStore(store)
    _, create = mem.make_memory_nodes(spy)
    with patch("src.agents.memory.extract_preferences", return_value=[]):
        create(_state())
    assert spy.puts == []
    assert _saved(store) == ["rock"]

def test_no_customer_id_is_noop():
    store, _, create = _nodes()
    with patch("src.agents.memory.extract_preferences", return_value=["jazz"]):
        assert create({"messages": [HumanMessage(content="I love jazz")]}) == {}

def test_extraction_failure_does_not_crash_or_save():
    store, _, create = _nodes()
    with patch("src.agents.memory.extract_preferences", side_effect=Exception("boom")):
        assert create(_state()) == {}
    assert _saved(store) is None


# ---------- load_memory ----------

def test_load_memory_formats_saved_preferences():
    store, load, _ = _nodes()
    _put(store, ["rock", "AC/DC"])
    assert load(_state())["loaded_memory"] == "Music Preferences: rock, AC/DC"

def test_load_memory_empty_for_new_customer():
    _, load, _ = _nodes()
    assert load(_state())["loaded_memory"] == ""

def test_memory_is_isolated_per_customer():
    store, load, _ = _nodes()
    _put(store, ["rock"], cid="5")
    assert load(_state(cid="6"))["loaded_memory"] == ""


# ---------- end to end through the graph ----------

def test_saved_preferences_reach_music_agent_on_next_turn():
    store = InMemoryStore()
    seen = []

    def fake_music(messages, loaded_memory=""):
        seen.append(loaded_memory)
        return "MUSIC ANSWER"

    with patch("src.agents.verification._extract_identifier", return_value="5"), \
         patch("src.agents.supervisor.decide_route", return_value=Route(agents=["music"])), \
         patch("src.agents.supervisor.run_music_agent", side_effect=fake_music), \
         patch("src.agents.memory.extract_preferences", side_effect=[["jazz"], []]):
        graph = build_graph(store=store)
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        graph.invoke({"messages": [HumanMessage(content="my id is 5, I love jazz")]}, cfg)
        graph.invoke({"messages": [HumanMessage(content="recommend something")]}, cfg)

    assert seen == ["", "Music Preferences: jazz"]


# ---------- prompt ----------

def test_extraction_prompt_distinguishes_questions_from_preferences():
    assert "Do you have rock?" in mem.EXTRACT_PROMPT
    assert "DO NOT save" in mem.EXTRACT_PROMPT