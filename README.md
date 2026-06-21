# GütenGraph

A dual-backend GraphRAG system over the top 100 Project Gutenberg books. Combines vector search (LanceDB) with graph traversal (KùzuDB), routed by a LangGraph supervisor. Built to run entirely on a consumer GPU with a 6 GB VRAM budget.

## How it works

```
User query → Supervisor (LangGraph) ──→ Vector Agent (LanceDB) ──→ Merge ──→ Answer
                                   └──→ Graph Agent (KùzuDB)  ──→
```

- **Vector backend**: 101K text chunks embedded with nomic-embed-text-v1.5, stored in LanceDB with IVF-PQ quantization
- **Graph backend**: characters, locations, themes, and typed relationships extracted from book text via micro-extraction, stored in KùzuDB
- **Supervisor**: classifies queries as vector, graph, or hybrid — routes accordingly
- **LangSmith**: traces every node, LLM call, and state transition; online evaluators score every answer

## Quick start

```bash
pip install -e ".[dev,local-embed]"
cp .env.example .env
python scripts/query.py "characters in Moby Dick"
```

## Extraction pipeline

Two passes over each book, designed around gemma4's ~500-word structured-extraction sweet spot:

```bash
# Phase 1: Embeddings (pass 1)
python scripts/embedding_server.py &
python scripts/ingest.py --pass 1

# Phase 2: Entity extraction (pass 2, needs Ollama)
ollama pull gemma4:latest
python scripts/ingest.py --pass 2
```

For high-quality extraction, use the micro-extraction harness:

```bash
python scripts/batch_extract.py --count 4
python scripts/post_process.py --apply
```

## Query modes

```bash
python scripts/query.py "atmosphere of Moby Dick"           # auto
python scripts/query.py --mode vector "describe isolation"  # vector only
python scripts/query.py --mode graph "characters in P&P"    # graph only
python scripts/query.py --mode hybrid "revenge themes"      # both
```

## Eval

```bash
python scripts/evaluate.py --create-dataset --run   # general queries
python scripts/evaluate_graph.py --create-dataset --run  # graph-optimized
```

Results compared at smith.langchain.com across vector/graph/hybrid modes.

## Tech

Python 3.11+, LangGraph, LanceDB, KùzuDB v0.11.3, gemma4 (Ollama), GPT-4o-mini (query-time), LangSmith, sentence-transformers, FastAPI.

## License

MIT
