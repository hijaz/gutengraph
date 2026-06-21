# GütenGraph

A Dual-Brain GraphRAG system over the **top 100 most-downloaded books** from [Project Gutenberg](https://www.gutenberg.org/). Demonstrates LangGraph multi-agent routing, LangSmith observability, and serverless LLMOps on AWS — with infrastructure costs kept under $20/month at rest.

The corpus is small by choice: 100 fully-processed books (complete entity extraction from every chapter) produces a richer knowledge graph than 75,000 shallowly-processed ones.

## The idea

Standard RAG retrieves by semantic similarity. Ask *"which Victorian orphan protagonists later became wealthy?"* and you get prose chunks that sound relevant — but no structured answer. GütenGraph adds a second storage backend and an intelligent router:

| Backend | What it stores | Best for |
|---------|---------------|----------|
| **LanceDB** (vector) | 91 million text chunks from all books | Atmospheric, descriptive, and thematic questions |
| **KùzuDB** (graph) | Characters, locations, themes, relationships extracted from book text + author/subject metadata from the catalog | Relational and multi-hop questions |

A LangGraph Supervisor classifies the query intent and routes to a specialist agent — or both, in hybrid mode. All runs are traced in LangSmith for observability and evaluation.

```
User query
    │
    ▼
[Supervisor]  ←── explicit mode flag bypasses classification
    ├──► [Vector Agent]  →  LanceDB ANN search
    ├──► [Graph Agent]   →  KùzuDB Cypher traversal
    └──► [Merge Node]    →  hybrid result synthesis (mode=hybrid only)
```

## Cost

| Phase | Approach | Cost |
|-------|---------|------|
| Book download (100 texts, ~50 MB) | On-demand HTTP per book | $0 |
| ~2M embeddings (Pass 1) | Local GPU + local embedding server | ~$0 + electricity |
| 100 books × full extraction (Pass 2) | Local GPU + Ollama, ~22 hrs | $0 + electricity |
| S3 upload + storage (at rest) | LanceDB + KùzuDB files | ~$3–5 one-time + ~$0.30/month |
| Query-time LLM | GPT-4o-mini at ~500 queries/month | ~$2–5/month |
| **Total project lifetime** | | **~$20–35** |

The alternative with managed services (Pinecone, Neptune, EKS) would be ~$1,500/month.

## Tech stack

- **LangGraph** — multi-agent graph with supervisor routing
- **LangSmith** — tracing, evaluation datasets, answer quality scoring
- **LanceDB + S3** — serverless vector store; 91M chunks, IVF-PQ quantised
- **KùzuDB v0.11.3** — embedded columnar property graph; Cypher queries *(archived Oct 2025 — MIT licensed, fully functional at this version)*
- **HuggingFace TEI** — high-throughput embedding inference (cloud)
- **sentence-transformers** — local embedding fallback (no Docker required)
- **Ollama / vLLM** — local and cloud LLM inference for entity extraction
- **FastAPI** — query API with `?mode=vector|graph|hybrid`
- **Terraform** — S3 bucket + IAM + optional spot instance provisioning

## Prerequisites

- Python 3.11+
- A CUDA-capable GPU (any architecture; see [Embedding backend](#embedding-backend) below)
- AWS account with S3 access (optional during development; required before full ingestion)

## Installation

```bash
git clone https://github.com/your-username/gutengraph.git
cd gutengraph
python -m venv .venv
source .venv/bin/activate          # Windows/WSL: source .venv/Scripts/activate

pip install -e ".[dev]"            # core dependencies
pip install -e ".[dev,local-embed]" # + sentence-transformers for local embedding server
```

## Configuration

```bash
cp .env.example .env
```

Edit `.env`. Minimum required for local development:

```bash
# No AWS or OpenAI keys needed for DRY_RUN ingestion
DRY_RUN=true

# WSL users: uncomment the D: drive block in .env to avoid filling C: drive
# DATA_DIR=/mnt/d/gutengraph-data
# LOCAL_LANCEDB_PATH=/mnt/d/gutengraph-data/lancedb
# KUZU_DB_PATH=/mnt/d/gutengraph-data/kuzu
```

Create data directories (WSL users: use the D: drive path instead):

```bash
mkdir -p ./data/{books,lancedb,kuzu} ./checkpoints
# WSL: mkdir -p /mnt/d/gutengraph-data/{books,lancedb,kuzu,checkpoints}
```

## Running ingestion

### Embedding backend

Choose one of two options for the embedding server. Both expose identical `/embed` and `/health` endpoints — no code changes needed between them.

**Option A — local Python server** (recommended for development, works on any GPU):

```bash
# In a separate terminal, keep running during Pass 1
python scripts/embedding_server.py
curl http://localhost:8080/health   # → OK
```

**Option B — TEI Docker** (higher throughput; use on cloud instances):

```bash
# Requires Docker + NVIDIA Container Toolkit
# Replace "turing-latest" with your GPU's tag:
#   GTX 16xx / RTX 20xx  →  turing-latest
#   RTX 30xx             →  ampere-latest
#   RTX 40xx             →  89-latest
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:turing-latest \
  --model-id nomic-ai/nomic-embed-text-v1.5 --dtype float16
```

> **Note:** TEI may fail with a `duplicate field max_position_embeddings` error on `nomic-embed-text-v1.5`. Use Option A (local server) instead — it has no config issues.

### Step 0 — Bulk download the corpus (do this once, before Pass 1)

Downloading books one-by-one during ingestion risks an IP ban from Gutenberg after sustained
bulk requests. rsync the full corpus first — it's the officially endorsed method, ~20 GB,
interruptible and resumable:

```bash
rsync -av --include="*.txt" --exclude="*" \
  rsync://rsync.gutenberg.org/gutenberg/ \
  /mnt/d/gutengraph-data/books/
# Local (non-WSL): replace path with ./data/books/
```

This transfers files named `pg{id}.txt`. The pipeline's `find_book_file()` handles both
this naming and its own `{id}.txt` convention — no renaming needed.

### Pass 1 — Embeddings

```bash
# With DRY_RUN=true in .env (100 books, ~5–10 minutes)
python scripts/ingest.py --pass 1

# Full corpus (~62K books, 4–7 days on a GTX Ti)
# Set DRY_RUN=false in .env first; run Step 0 rsync before this
python scripts/ingest.py --pass 1
```

After Pass 1 completes, sync to S3:

```bash
aws s3 sync ./data/lancedb s3://your-bucket/vectors
```

### Pass 2 — Entity extraction

Requires Ollama running with a generative model. Stop TEI first (VRAM constraint):

```bash
ollama pull mistral
# In a separate terminal:
ollama serve

python scripts/ingest.py --pass 2
```

### Inspect the graph visually

[Kùzu Explorer](https://github.com/kuzudb/explorer) is the official browser UI for KùzuDB — schema view, Cypher shell, and force-directed graph visualisation.

```bash
# Read-only mode — safe to run while Pass 2 is in progress
docker run -p 8000:8000 \
  -v /mnt/d/gutengraph-data/kuzu:/database \
  -e MODE=READ_ONLY \
  --rm kuzudb/explorer:0.11.3
```

Open `http://localhost:8000`. If `:latest` pulls a version past v0.11.3, pin to `0.11.3` as shown above.

A useful first query:

```cypher
MATCH (b:Book)<-[:APPEARS_IN]-(ch:Character)
RETURN b, ch LIMIT 50
```

> **WSL note:** Replace `/mnt/d/gutengraph-data/kuzu` with `./data/kuzu` if using the default local paths.

### Validate after DRY_RUN

```python
import lancedb, kuzu

db = lancedb.connect("./data/lancedb")
tbl = db.open_table("book_chunks")
print(f"Chunks: {len(tbl):,}")          # expect ~5K–40K for 100 books

kdb = kuzu.Database("./data/kuzu")
conn = kuzu.Connection(kdb)
print(conn.execute("MATCH (b:Book) RETURN COUNT(b)").get_next())
print(conn.execute("MATCH (a:Author) RETURN COUNT(a)").get_next())
print(conn.execute("MATCH (c:Character) RETURN COUNT(c)").get_next())
print(conn.execute("MATCH (o:Object) RETURN COUNT(o)").get_next())
print(conn.execute("MATCH (e:Event) RETURN COUNT(e)").get_next())

# Cross-entity query — characters and the objects they interact with
print(conn.execute(
    "MATCH (c:Character)-[r:INTERACTS_WITH]->(o:Object) "
    "RETURN c.name, r.interaction_type, o.name, o.object_type LIMIT 10"
).get_as_df())
```

## Project structure

```
gutengraph/
├── .env.example                    environment variable template
├── pyproject.toml                  package definition and dependencies
├── scripts/
│   ├── ingest.py                   ingestion pipeline launcher
│   └── embedding_server.py         local TEI-compatible embedding server
├── src/gutengraph/
│   ├── config.py                   pydantic-settings singleton
│   ├── ingestion/
│   │   ├── catalog.py              parses Gutenberg RDF catalog → BookRecord list
│   │   ├── cleaner.py              strips boilerplate + OCR artifacts
│   │   ├── chunker.py              recursive token-bounded text splitting
│   │   ├── downloader.py           book download with retry + rate limiting
│   │   ├── embedder.py             TEI HTTP client + Matryoshka truncation
│   │   ├── extractor.py            Ollama entity extraction (Pass 2)
│   │   ├── checkpoint.py           JSON-backed resumable progress tracking
│   │   └── pipeline.py             orchestrates both passes with rich terminal output
│   ├── graph/
│   │   ├── schema.py               KùzuDB DDL (node + relationship tables)
│   │   └── store.py                graph CRUD — upsert books, authors, characters
│   └── vector/
│       ├── store.py                LanceDB table management + IVF-PQ index creation
│       └── search.py               ANN search with metadata filtering
├── docs/
│   └── LEARNING_LOG.md             article draft (gitignored)
└── infra/
    └── terraform/                  (Phase 6 — S3, IAM, optional spot instance)
```

**Coming next:** `agents/` (LangGraph graph), `api/` (FastAPI), `evals/` (LangSmith datasets), `infra/terraform/`.

## Development workflow

```bash
# Run the test suite
pytest

# Lint and type-check
ruff check src/
mypy src/

# DRY_RUN against 100 books (fast iteration)
DRY_RUN=true python scripts/ingest.py --pass 1
```

## License

[MIT](LICENSE)
