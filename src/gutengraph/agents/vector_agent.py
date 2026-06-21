from __future__ import annotations

import logging

import httpx

from langchain_core.messages import AIMessage

from gutengraph.agents.state import GutenState
from gutengraph.config import get_settings
from gutengraph.vector.search import search_chunks
from gutengraph.vector.store import get_table

logger = logging.getLogger(__name__)


def vector_agent(state: GutenState) -> dict:
    settings = get_settings()

    # Use local LanceDB during development; fall back to S3 URI if local doesn't exist
    from pathlib import Path
    lancedb_uri = (
        settings.local_lancedb_path
        if Path(settings.local_lancedb_path).exists()
        else settings.lancedb_uri
    )

    # Swap the URI on a temporary Settings-like object without mutating the singleton
    class _S:
        pass
    cfg = _S()
    cfg.__dict__.update(settings.model_dump())
    cfg.lancedb_uri = lancedb_uri  # type: ignore[attr-defined]

    try:
        with httpx.Client() as client:
            results = search_chunks(
                state["query"],
                limit=5,
                client=client,
                settings=cfg,  # type: ignore[arg-type]
            )
        formatted = [
            {
                "gutenberg_id": r.gutenberg_id,
                "title":        r.title,
                "authors":      r.authors,
                "text":         r.text,
                "score":        r.score,
            }
            for r in results
        ]
        summary_parts = [f"Vector search returned {len(results)} chunks:"]
        for r in formatted:
            summary_parts.append(f"  [{r['score']:.4f}] {r['title']}: {r['text'][:120]}...")
        return {
            "vector_results": formatted,
            "messages": [AIMessage(content="\n".join(summary_parts))],
        }
    except Exception as exc:
        logger.warning("Vector search failed: %s", exc)
        return {
            "vector_results": [],
            "messages": [AIMessage(content=f"Vector search failed: {exc}")],
        }
