from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from gutengraph.config import Settings, get_settings
from gutengraph.ingestion.embedder import embed_query
from gutengraph.vector.store import TABLE_NAME, get_table

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    gutenberg_id: int
    chunk_index:  int
    title:        str
    authors:      list[str]
    subjects:     list[str]
    text:         str
    score:        float   # cosine distance — lower means more similar


def search_chunks(
    query: str,
    limit: int = 10,
    where: str | None = None,
    client: httpx.Client | None = None,
    settings: Settings | None = None,
) -> list[SearchResult]:
    """
    Embed a query and run ANN search over LanceDB.

    Connects to the S3 URI at query time (settings.lancedb_uri) — not the
    local ingestion path. After running `aws s3 sync`, the S3 table is the
    canonical read path for the agent layer.

    Args:
        query:   natural language question
        limit:   number of chunks to return
        where:   SQL filter on metadata, e.g. "gutenberg_id = 2701"
                 or "array_has(authors, 'Dickens, Charles')"
        client:  optional shared httpx.Client; creates one if omitted
        settings: optional; uses global singleton if omitted

    Returns:
        SearchResult list ordered by similarity, most similar first

    Example:
        results = search_chunks(
            "a captain obsessed with revenge at sea",
            limit=5,
            where="array_has(subjects, 'Sea stories')"
        )
    """
    cfg = settings or get_settings()
    table = get_table(cfg.lancedb_uri, cfg.embedding_dim)

    own_client = client is None
    http = client or httpx.Client()
    try:
        query_vector = embed_query(query, http, cfg.tei_base_url, cfg.embedding_dim)
    finally:
        if own_client:
            http.close()

    q = table.search(query_vector).limit(limit).metric("cosine")
    if where:
        q = q.where(where, prefilter=True)

    return [
        SearchResult(
            gutenberg_id=row["gutenberg_id"],
            chunk_index=row["chunk_index"],
            title=row["title"],
            authors=list(row["authors"]),
            subjects=list(row["subjects"]),
            text=row["text"],
            score=float(row.get("_distance", 0.0)),
        )
        for row in q.to_list()
    ]
