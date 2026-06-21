#!/usr/bin/env python
"""
GütenGraph ingestion launcher.
Configure DRY_RUN, DATA_DIR, etc. in .env before running.

    python scripts/ingest.py            # both passes
    python scripts/ingest.py --pass 1   # embeddings only (needs TEI running)
    python scripts/ingest.py --pass 2   # extraction only (needs Ollama running)
"""
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

from gutengraph.ingestion.pipeline import run_pipeline

parser = argparse.ArgumentParser(description="Run GütenGraph ingestion pipeline")
parser.add_argument(
    "--pass", dest="only_pass", type=int, default=0, choices=[0, 1, 2],
    help="0=both, 1=embeddings only, 2=extraction only",
)
args = parser.parse_args()
run_pipeline(only_pass=args.only_pass)
