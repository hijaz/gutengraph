from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from gutengraph.agents.llm import get_llm
from gutengraph.agents.state import GutenState

_SYSTEM = """\
You are a query router for a literary knowledge system with two retrieval backends:

  vector  — semantic / embedding search over book text (chunks, prose, atmosphere, themes)
  graph   — structured Cypher traversal over a property graph (characters, relationships,
             events, objects, cross-book connections)

Classify the user query into exactly one of: vector, graph, hybrid

Rules:
- "vector"  for questions about writing style, atmosphere, mood, prose quotes, thematic descriptions
- "graph"   for questions about specific entities, relationships, counts, or multi-hop connections
             (e.g. "which characters interact with the white whale?", "books set in arctic climates")
- "hybrid"  when both perspectives help (e.g. "describe how isolation is portrayed in Gothic Horror books")

Reply with ONLY one word: vector, graph, or hybrid"""


def supervisor(state: GutenState) -> dict:
    if state.get("mode", "auto") != "auto":
        routed = state["mode"]
        return {"routed_to": routed}

    llm = get_llm(temperature=0)
    response = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=state["query"]),
    ])
    routed = response.content.strip().lower()
    if routed not in ("vector", "graph", "hybrid"):
        routed = "hybrid"

    return {
        "routed_to": routed,
        "messages":  [response],
    }
