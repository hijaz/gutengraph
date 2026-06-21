# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install with all dev + local embedding dependencies
pip install -e ".[dev,local-embed]"

# Run the test suite (asyncio_mode = "auto" in pyproject.toml)
pytest
pytest -k "test_name"              # single test
pytest --cov=src/gutengraph        # with coverage

# Lint and type-check
ruff check src/
ruff check --fix src/              # auto-fix
mypy src/                          # strict mode, ignore_missing_imports

# Ingestion (configure .env first)
python scripts/ingest.py                # both passes
DRY_RUN=true python scripts/ingest.py --pass 1   # ~5-10 min with 100 books
python scripts/ingest.py --pass 2        # extraction only (needs Ollama running)

# Start the local embedding server (keep running during Pass 1)
python scripts/embedding_server.py

# Interactive query after ingestion
python scripts/query.py                          # interactive REPL
python scripts/query.py "characters in Moby Dick"
python scripts/query.py --mode graph "books set in arctic climates"

# Graph inspection
python scripts/graph_stats.py             # entity + relationship counts
python scripts/graph_stats.py --samples   # counts + 3 sample rows per type

# Patch bad Genre nodes from Gemma bare-string bug
python scripts/patch_genres.py
```

## Architecture

GütenGraph is a Dual-Brain GraphRAG system: LangGraph routes queries to either a vector backend (LanceDB/S3 over text chunks) or a graph backend (KùzuDB over extracted entities), or both in hybrid mode.

### Query-time agent graph (`src/gutengraph/agents/`)

The LangGraph `StateGraph` is compiled at module-level (`agents/graph.py → app`). Nodes:

1. **Supervisor** (`supervisor.py`) — If `mode == "auto"`, classifies the query as `vector | graph | hybrid` via an LLM call. Otherwise passes through the explicitly requested mode.
2. **Vector Agent** (`vector_agent.py`) — Embeds the query using the nomic `search_query:` prefix, runs ANN search against LanceDB.
3. **Graph Agent** (`graph_agent.py`) — Generates Cypher from the query + schema, executes against KùzuDB. The full schema is inlined as a string constant (`_SCHEMA`) for the LLM prompt.
4. **Merge** (`merge.py`) — Synthesises a final answer from retrieved evidence (vector chunks + graph rows).

Routing: `supervisor → vector_agent → [graph_agent | merge] → merge → END`. Hybrid mode visits both backends; pure vector/graph skips the unused one.

Shared state is typed via `GutenState` (`state.py`), a `TypedDict` with `messages` using LangGraph's `add_messages` reducer — this enables LangSmith tracing of all LLM calls through the message list.

The `get_llm()` factory (`llm.py`) tries OpenAI first (if a real key is set), then falls back to local Ollama. The OpenAI key check is `not key.startswith("sk-...")` — so the placeholder `sk-...` in `.env.example` is treated as "no key."

### Ingestion pipeline (`src/gutengraph/ingestion/`)

Two-pass architecture, orchestrated by `pipeline.py`:

**Pass 1 — Embeddings:** download → clean (strip Gutenberg boilerplate) → chunk (recursive token-bounded via tiktoken) → embed (TEI-compatible HTTP endpoint) → write to local LanceDB. Books process in rolling batches of 100 with rich terminal progress. Checkpointed via `checkpoint.py` so runs are resumable.

**Pass 2 — Entity extraction:** Load cleaned text → split into 3000-token sections → Ollama extraction (JSON mode) → KùzuDB MERGE. Also resumable via checkpoints.

A **bibliographic pre-pass** runs before both: it parses `rdf-files.tar.bz2` (the full Gutenberg catalog) using xml.etree (not rdflib — 40s vs hours for 75K records) and writes Author/Subject/Book nodes so they exist when Pass 2 tries to create `APPEARS_IN` edges.

Key ingestion modules:
- `catalog.py` — Parses Gutenberg RDF/XML catalog, sorts by download count. English-only filter.
- `downloader.py` — Downloads books one-by-one (HTTP) or finds them in a pre-rsync'd directory.
- `cleaner.py` — Strips Gutenberg header/footer boilerplate and OCR artifacts.
- `chunker.py` — `chunk_book()` for embedding (token-bounded, overlapping); `split_into_sections()` for extraction (longer sequential sections, no overlap).
- `embedder.py` — HTTP client for TEI-compatible `/embed` endpoint. Applies nomic task prefixes: `search_document:` for chunks, `search_query:` for queries. Matryoshka truncation: slices full 768-dim vectors to 256 after receiving them.
- `extractor.py` — Sends book sections to Ollama with a detailed entity JSON schema. Coerces string-or-list with `_as_list()` (Gemma sometimes returns bare strings for array fields).

### Graph store (`src/gutengraph/graph/`)

- `schema.py` — DDL for 13 node tables + 14 relationship tables. Node DDL runs before relationship DDL (KùzuDB enforces this). All use `IF NOT EXISTS` for idempotency.
- `store.py` — Module-level lazy singleton connection. `upsert_book_record()` handles bibliographic metadata. `upsert_extracted_entities()` handles all LLM-extracted entities via MERGE (idempotent — same entity in multiple sections resolves to one node).

Entity IDs are compound: `"{name}_{gutenberg_id}"` for book-scoped entities (Character, Location, Object, Event, Symbol). Shared concept nodes (Theme, Concept, TimePeriod, Atmosphere, Genre) use their label as the primary key — cross-book by design.

Safety: `_VALID_ENTITY_TYPES` whitelist prevents injection in f-string Cypher queries from LLM-produced `from_type`/`to_type` values.

**KùzuDB reserved word:** `desc` is parsed as the Cypher `DESC` keyword. Use `$description` as the parameter name instead.

### Vector store (`src/gutengraph/vector/`)

- `store.py` — LanceDB table management. Schema uses `pa.list_(pa.float32(), dim)` (fixed-size list) for ANN indexing. IVP-PQ index (`create_ann_index`) built once after ingestion completes — brute-force fallback until then.
- `search.py` — Embeds query, runs `.search().metric("cosine")`, supports `where` prefilters. Returns `SearchResult` dataclass.

### Configuration (`config.py`)

Single `Settings` pydantic-settings model, loaded from `.env`. Cached via `@lru_cache` on `get_settings()`. All environment variables are snake_case but match UPPER_CASE in `.env` (pydantic-settings handles this).

### Scripts

All under `scripts/` and import from `src/` via `sys.path.insert`. Designed to be run from the repo root without installing the package:
- `ingest.py` — thin argparse wrapper around `run_pipeline()`
- `query.py` — interactive REPL (`!v`/`!g`/`!h` prefixes force routing) or single-query mode; invokes the compiled LangGraph `app`
- `embedding_server.py` — FastAPI server exposing TEI-compatible `/embed` and `/health`; uses sentence-transformers as a drop-in replacement when TEI Docker fails
- `graph_stats.py` — diagnostic: node/relationship counts and sample rows from KùzuDB
- `patch_genres.py` — targeted data repair: re-queries Ollama to fix single-character Genre nodes caused by Gemma returning bare strings

### Data flow

```
Gutenberg catalog (rdf-files.tar.bz2)
  → catalog.py (xml.etree parsing, English-only, sort by downloads)
  → Bibliographic pre-pass (Book/Author/Subject nodes in KùzuDB)
  → Pass 1: download → clean → chunk → embed → LanceDB (local)
  → Pass 2: clean → split sections → Ollama extract → KùzuDB MERGE
  → Query: supervisor → vector/graph agents → merge → answer
```
