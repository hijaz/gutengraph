#!/usr/bin/env python
"""
Interactive query interface for GütenGraph.

Usage:
    python scripts/query.py                          # interactive prompt
    python scripts/query.py "which characters interact with the white whale?"
    python scripts/query.py --mode graph "books set in arctic climates"
    python scripts/query.py --mode vector "describe the atmosphere of isolation"
    python scripts/query.py --mode hybrid "how is revenge portrayed in Gothic Horror?"

Requires:
    - OPENAI_API_KEY set in .env
    - KùzuDB at KUZU_DB_PATH (run Pass 2 first)
    - Embedding server at TEI_BASE_URL for vector/hybrid mode
      (python scripts/embedding_server.py in a separate terminal)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gutengraph.agents.graph import app
from gutengraph.agents.state import GutenState


def run_query(query: str, mode: str = "auto") -> None:
    print(f"\nQuery : {query}")
    print(f"Mode  : {mode}\n")

    initial: GutenState = {
        "query":          query,
        "mode":           mode,   # type: ignore[typeddict-item]
        "routed_to":      "",
        "vector_results": [],
        "graph_results":  [],
        "cypher":         "",
        "answer":         "",
        "messages":       [],
    }

    result = app.invoke(initial)

    print(f"Routed to : {result['routed_to']}")
    if result.get("cypher"):
        print(f"Cypher    : {result['cypher'][:120]}{'…' if len(result['cypher']) > 120 else ''}")
    if result.get("vector_results"):
        print(f"Vector    : {len(result['vector_results'])} chunks")
    if result.get("graph_results"):
        print(f"Graph     : {len(result['graph_results'])} rows")
    print(f"\n{'─'*60}")
    print(result["answer"])
    print(f"{'─'*60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", help="Query string (omit for interactive mode)")
    parser.add_argument("--mode", default="auto", choices=["auto", "vector", "graph", "hybrid"])
    args = parser.parse_args()

    if args.query:
        run_query(args.query, args.mode)
    else:
        print("GütenGraph — type a question, Ctrl-C to exit")
        print("Flags: prefix with  !v  !g  !h  to force vector / graph / hybrid\n")
        while True:
            try:
                raw = input(">>> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not raw:
                continue
            mode = "auto"
            if raw.startswith("!v "):
                mode, raw = "vector", raw[3:]
            elif raw.startswith("!g "):
                mode, raw = "graph", raw[3:]
            elif raw.startswith("!h "):
                mode, raw = "hybrid", raw[3:]
            run_query(raw, mode)


if __name__ == "__main__":
    main()
