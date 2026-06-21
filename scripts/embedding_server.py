#!/usr/bin/env python
"""
Drop-in replacement for TEI when Docker/GPU issues prevent it from starting.

Exposes the same /embed and /health endpoints as HuggingFace TEI so embedder.py
needs zero changes. Use for local development; use TEI on cloud instances for
higher throughput via Flash Attention and dynamic batching.

Known issue this works around:
    nomic-embed-text-v1.5 has a duplicate field in config.json that TEI's strict
    Rust/serde parser rejects. sentence-transformers is unaffected.

Usage:
    pip install -e ".[dev,local-embed]"
    python scripts/embedding_server.py   # keep running in a separate terminal

Throughput: ~200–400 embeddings/sec on a GTX Ti (vs ~600–1200 with TEI).
"""
import logging

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

_MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
_PORT = 8080

app = FastAPI(title="local-embed", description="TEI-compatible local embedding server")

logger.info("Loading %s …", _MODEL_ID)
_model = SentenceTransformer(_MODEL_ID, trust_remote_code=True)
_model.max_seq_length = 512
_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = _model.to(_device)
logger.info("Model ready on %s", _device)


class _EmbedRequest(BaseModel):
    inputs: list[str]
    normalize: bool = True
    truncate: bool = True


@app.post("/embed")
def embed(req: _EmbedRequest) -> list[list[float]]:
    with torch.no_grad():
        vectors = _model.encode(
            req.inputs,
            normalize_embeddings=req.normalize,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return vectors.tolist()


@app.get("/health")
def health() -> str:
    return "OK"


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=_PORT, log_level="info")
