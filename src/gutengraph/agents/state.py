from __future__ import annotations

from typing import Annotated, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class GutenState(TypedDict):
    query:          str
    mode:           Literal["auto", "vector", "graph", "hybrid"]
    routed_to:      str                          # what supervisor decided
    vector_results: list[dict]
    graph_results:  list[dict]
    cypher:         str                          # generated Cypher, kept for tracing
    answer:         str
    messages:       Annotated[list[BaseMessage], add_messages]
