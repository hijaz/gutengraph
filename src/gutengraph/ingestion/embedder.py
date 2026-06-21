from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from gutengraph.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

# nomic-embed-text-v1.5 uses asymmetric task prefixes.
# Omitting these silently degrades retrieval quality — they are NOT optional.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    embedding: list[float]


def embed_batch(
    chunks: list[Chunk],
    client: httpx.Client,
    base_url: str,
    truncate_dim: int = 256,
) -> list[EmbeddedChunk]:
    """
    Send a batch of Chunks to a local TEI server; return chunks paired with embeddings.

    TEI's /embed endpoint accepts a list of strings and returns a 2D float array.
    We apply the nomic document prefix here and perform Matryoshka truncation
    in-process — TEI returns full 768-dim vectors; we slice to truncate_dim.

    Args:
        chunks: list of Chunk objects to embed
        client: shared httpx.Client (caller owns lifecycle)
        base_url: TEI server root, e.g. "http://localhost:8080"
        truncate_dim: target dimensionality after Matryoshka truncation

    Returns:
        EmbeddedChunk list in the same order as the input chunks
    """
    texts = [DOCUMENT_PREFIX + c.text for c in chunks]

    payload = {
        "inputs": texts,
        "normalize": True,   # L2-normalise for cosine similarity
        "truncate": True,    # silently truncate inputs beyond model max length
    }

    response = client.post(f"{base_url}/embed", json=payload, timeout=120.0)
    response.raise_for_status()

    vectors: list[list[float]] = response.json()

    # Matryoshka truncation — slice after receiving full-dim vectors.
    # 256 dims retains ~97% of 768-dim recall for nomic-embed-text-v1.5.
    if truncate_dim and truncate_dim < len(vectors[0]):
        vectors = [v[:truncate_dim] for v in vectors]

    return [
        EmbeddedChunk(chunk=c, embedding=v)
        for c, v in zip(chunks, vectors)
    ]


def embed_query(
    query: str,
    client: httpx.Client,
    base_url: str,
    truncate_dim: int = 256,
) -> list[float]:
    """
    Embed a single query string for ANN retrieval.

    Uses the query task prefix, which is asymmetric with the document prefix.
    This asymmetry is required — nomic-embed-text was trained with it.
    """
    payload = {
        "inputs": [QUERY_PREFIX + query],
        "normalize": True,
        "truncate": True,
    }
    response = client.post(f"{base_url}/embed", json=payload, timeout=30.0)
    response.raise_for_status()

    vectors: list[list[float]] = response.json()
    v = vectors[0]
    if truncate_dim and truncate_dim < len(v):
        v = v[:truncate_dim]
    return v
