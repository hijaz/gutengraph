from __future__ import annotations

import logging
from pathlib import Path

import lancedb
import pyarrow as pa

from gutengraph.config import Settings, get_settings
from gutengraph.ingestion.embedder import EmbeddedChunk

logger = logging.getLogger(__name__)

TABLE_NAME = "book_chunks"

# Module-level cache keyed by URI so both local (ingestion) and S3 (query-time)
# connections can coexist without reopening on every call.
_tables: dict[str, lancedb.table.Table] = {}


def _make_schema(dim: int) -> pa.Schema:
    # pa.list_(pa.float32(), dim) creates a FixedSizeList — LanceDB uses this to
    # identify the vector column for ANN indexing. Variable-length lists won't work.
    return pa.schema([
        pa.field("id",           pa.string()),
        pa.field("gutenberg_id", pa.int32()),
        pa.field("chunk_index",  pa.int32()),
        pa.field("title",        pa.string()),
        pa.field("authors",      pa.list_(pa.string())),
        pa.field("subjects",     pa.list_(pa.string())),
        pa.field("token_count",  pa.int32()),
        pa.field("text",         pa.string()),
        pa.field("vector",       pa.list_(pa.float32(), dim)),
    ])


def get_table(uri: str, dim: int) -> lancedb.table.Table:
    """
    Open (or create) the LanceDB table at the given URI.

    For ingestion: pass settings.local_lancedb_path (a local directory).
    For queries:   pass settings.lancedb_uri (the s3:// URI after sync).

    Both paths use the same table name and schema, so the sync is just a
    file copy — no schema migration needed.
    """
    if uri not in _tables:
        db = lancedb.connect(uri)
        try:
            _tables[uri] = db.open_table(TABLE_NAME)
            logger.info("Opened LanceDB table '%s' at %s", TABLE_NAME, uri)
        except Exception:
            _tables[uri] = db.create_table(TABLE_NAME, schema=_make_schema(dim))
            logger.info("Created LanceDB table '%s' (dim=%d) at %s", TABLE_NAME, dim, uri)
    return _tables[uri]


def append_embedded_chunks(
    embedded_chunks: list[EmbeddedChunk],
    settings: Settings | None = None,
) -> None:
    """
    Append a batch of embedded chunks to the local LanceDB table.

    Writes to local_lancedb_path (disk), not the S3 URI — see LEARNING_LOG
    for why we write locally during ingestion and sync to S3 afterwards.
    """
    cfg = settings or get_settings()
    table = get_table(cfg.local_lancedb_path, cfg.embedding_dim)

    rows = [
        {
            "id":           f"{ec.chunk.gutenberg_id}_{ec.chunk.chunk_index}",
            "gutenberg_id": ec.chunk.gutenberg_id,
            "chunk_index":  ec.chunk.chunk_index,
            "title":        ec.chunk.title,
            "authors":      ec.chunk.authors,
            "subjects":     ec.chunk.subjects,
            "token_count":  ec.chunk.token_count,
            "text":         ec.chunk.text,
            "vector":       ec.embedding,
        }
        for ec in embedded_chunks
    ]
    table.add(rows)
    logger.debug("Appended %d chunks to LanceDB", len(rows))


def create_ann_index(settings: Settings | None = None) -> None:
    """
    Build the IVF-PQ ANN index on the vector column.

    Run once after ingestion is complete — not during ingestion.
    LanceDB silently falls back to brute-force search until this is called,
    which is fine for early development against a 100-book DRY_RUN corpus.

    num_partitions: IVF cell count. Rule of thumb: sqrt(n_rows).
        For 91M rows: sqrt(91_000_000) ≈ 9,539 → use 10_000.
    num_sub_vectors: PQ compression. 256 dims / 8 = 32 dims per sub-vector.
        More sub-vectors = better recall, more RAM at query time.
    """
    cfg = settings or get_settings()
    table = get_table(cfg.local_lancedb_path, cfg.embedding_dim)
    logger.info("Building IVF-PQ index (num_partitions=10000, num_sub_vectors=8) …")
    table.create_index(num_partitions=10_000, num_sub_vectors=8)
    logger.info("IVF-PQ index built")
