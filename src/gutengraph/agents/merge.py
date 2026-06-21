from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from gutengraph.agents.llm import get_llm
from gutengraph.agents.state import GutenState

_SYSTEM = """\
You are a literary research assistant. Answer the user's question using the
retrieved evidence below.

Critical rules:
- Write in prose paragraphs, NOT JSON, NOT markdown tables.
- Only use information present in the evidence. If characters or facts are not
  in the evidence, do not mention them.
- Stay within the book(s) mentioned in the evidence. Do not bring in characters
  or facts from other books unless they appear in the evidence.
- Be specific: cite atmosphere labels, character names, and text excerpts from
  the evidence.
- If the evidence is sparse or irrelevant, say so rather than inventing."""


def _truncate_char_list(char_list: list, max_chars: int = 8) -> list:
    """Truncate a character list to avoid overwhelming the merge LLM."""
    if len(char_list) <= max_chars:
        return char_list
    return char_list[:max_chars] + [f"... and {len(char_list) - max_chars} more"]


def merge(state: GutenState) -> dict:
    vector_results = state.get("vector_results") or []
    graph_results  = state.get("graph_results")  or []

    # ── Build evidence block ──────────────────────────────────────────────────
    parts: list[str] = []

    if vector_results:
        parts.append("=== Semantic search results (book text excerpts) ===")
        for r in vector_results[:5]:
            parts.append(f"[{r['title']}]\n{r['text'][:400]}")

    if graph_results:
        parts.append("=== Graph query results (structured facts) ===")
        # Truncate large character lists in each row to avoid context overflow
        truncated: list[dict] = []
        for row in graph_results[:15]:
            trow: dict = {}
            for k, v in row.items():
                if isinstance(v, list) and len(v) > 10:
                    trow[k] = _truncate_char_list(v, max_chars=8)
                elif isinstance(v, str) and len(v) > 500:
                    trow[k] = v[:500] + "..."
                else:
                    trow[k] = v
            truncated.append(trow)
        parts.append(json.dumps(truncated, indent=2, default=str))

        if state.get("cypher"):
            cypher = state["cypher"]
            parts.append(f"(Cypher: {cypher[:150]})")

    if not parts:
        return {"answer": "No results found for this query."}

    evidence = "\n\n".join(parts)

    # ── Synthesise answer ─────────────────────────────────────────────────────
    llm = get_llm(temperature=0.3)
    answer_msg = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"Question: {state['query']}\n\nEvidence:\n{evidence}"),
    ])

    return {
        "answer":   answer_msg.content,
        "messages": [answer_msg],
    }
