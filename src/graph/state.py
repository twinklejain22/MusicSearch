from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: Optional[str]
    loaded_memory: str
    plan: list[str]      # which agents to run, in order
    answers: list[str]   # answers collected from agents this turn


class UserInput(BaseModel):
    identifier: str = Field(
        description=(
            "The single customer identifier in the user's message: a numeric "
            "customer ID, an email address, or a phone number. "
            "Use an empty string if none is present."
        )
    )