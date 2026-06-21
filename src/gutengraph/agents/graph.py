from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from gutengraph.agents.graph_agent import graph_agent
from gutengraph.agents.merge import merge
from gutengraph.agents.state import GutenState
from gutengraph.agents.supervisor import supervisor
from gutengraph.agents.vector_agent import vector_agent


def _route_supervisor(state: GutenState) -> Literal["vector_agent", "graph_agent"]:
    # hybrid and vector both start at vector_agent
    if state["routed_to"] in ("vector", "hybrid"):
        return "vector_agent"
    return "graph_agent"


def _route_vector(state: GutenState) -> Literal["graph_agent", "merge"]:
    # hybrid continues to graph_agent after vector; pure vector goes straight to merge
    if state["routed_to"] == "hybrid":
        return "graph_agent"
    return "merge"


def build_graph() -> StateGraph:
    builder = StateGraph(GutenState)

    builder.add_node("supervisor",   supervisor)
    builder.add_node("vector_agent", vector_agent)
    builder.add_node("graph_agent",  graph_agent)
    builder.add_node("merge",        merge)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor",   _route_supervisor)
    builder.add_conditional_edges("vector_agent", _route_vector)
    builder.add_edge("graph_agent", "merge")
    builder.add_edge("merge", END)

    return builder.compile()


# Module-level singleton — import and call directly
app = build_graph()
