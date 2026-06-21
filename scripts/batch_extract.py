#!/usr/bin/env python
"""
Batch micro-extraction over the top N books by download count.

Usage:
    python scripts/batch_extract.py           # top 4 books
    python scripts/batch_extract.py --count 10
"""
from __future__ import annotations

import argparse, logging, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

from gutengraph.config import get_settings
from gutengraph.ingestion.catalog import parse_catalog, BookRecord
from gutengraph.ingestion.cleaner import clean_text
from gutengraph.ingestion.downloader import find_book_file
from gutengraph.ingestion.micro_extractor import micro_extract_full
from gutengraph.graph.store import get_connection, upsert_extracted_entities
from gutengraph.graph.schema import init_schema

logger = logging.getLogger(__name__)


def run_book(record: BookRecord, data_dir: Path, settings) -> dict:
    """Run full extraction on one book. Returns stats dict."""
    book_id = record.gutenberg_id
    logger.info("=" * 60)
    logger.info("Book %d: %s", book_id, record.title[:70])
    logger.info("=" * 60)

    # Load text
    txt_path = find_book_file(book_id, data_dir / "books")
    if not txt_path:
        logger.error("Book %d not on disk — skipping", book_id)
        return {"id": book_id, "status": "missing"}

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    text = clean_text(raw)

    # Strip table of contents / front matter
    import re as _re
    ch1_matches = list(_re.finditer(r"CHAPTER 1\.", text))
    if len(ch1_matches) >= 2:
        text = text[ch1_matches[1].start():]

    words = len(text.split())
    logger.info("Loaded: %s — %,d words", txt_path.name, words)

    # Extract
    t0 = time.monotonic()
    try:
        entities = micro_extract_full(
            text, record, settings.extraction_ollama_url,
            settings.extraction_llm_model)
    except Exception as exc:
        logger.error("Extraction failed: %s", exc)
        return {"id": book_id, "status": "error", "error": str(exc)}

    elapsed = time.monotonic() - t0

    # Write to KùzuDB
    logger.info("Writing to KùzuDB...")
    try:
        upsert_extracted_entities(entities, record)
    except Exception as exc:
        logger.error("Write failed: %s", exc)
        return {"id": book_id, "status": "write_error", "error": str(exc)}

    stats = {
        "id": book_id,
        "title": record.title[:60],
        "status": "ok",
        "words": words,
        "elapsed_min": round(elapsed / 60, 1),
        "characters": len(entities.characters),
        "locations": len(entities.locations),
        "objects": len(entities.objects),
        "events": len(entities.events),
        "symbols": len(entities.symbols),
        "relationships": len(entities.relationships),
        "interactions": len(entities.interactions),
        "causes": len(entities.causes),
        "themes": len(entities.themes),
        "atmosphere": len(entities.atmosphere),
        "concepts": len(entities.concepts),
    }

    logger.info("Done: %d chars, %d locs, %d objs, %d events, %d rels, %d themes — %s min",
                stats["characters"], stats["locations"], stats["objects"],
                stats["events"], stats["relationships"], stats["themes"],
                stats["elapsed_min"])

    return stats


def main():
    parser = argparse.ArgumentParser(description="Batch micro-extraction over top N books")
    parser.add_argument("--count", type=int, default=4, help="Number of books to process")
    args = parser.parse_args()

    settings = get_settings()
    data_dir = Path(settings.data_dir)

    # Parse catalog
    catalog_path = data_dir / "catalog.tar.bz2"
    if not catalog_path.exists():
        logger.error("Catalog not found at %s — download first", catalog_path)
        sys.exit(1)

    logger.info("Parsing catalog...")
    records = parse_catalog(catalog_path)
    books = records[:args.count]

    logger.info("Top %d books selected:", args.count)
    for i, r in enumerate(books):
        on_disk = find_book_file(r.gutenberg_id, data_dir / "books")
        logger.info("  %d. [%d] %s — %s",
                    i + 1, r.gutenberg_id, r.title[:60],
                    "on disk" if on_disk else "MISSING")

    # Ensure KùzuDB is initialized
    logger.info("Initializing KùzuDB...")
    conn = get_connection()
    init_schema(conn)

    # Write Book nodes (bibliographic pre-pass)
    for record in books:
        try:
            upsert_extracted_entities.__wrapped__  # noop, just checking
        except Exception:
            pass
        from gutengraph.graph.store import upsert_book_record
        upsert_book_record(record, conn)

    logger.info("Starting extraction of %d books...\n", len(books))

    all_stats = []
    total_start = time.monotonic()

    for i, record in enumerate(books):
        logger.info(f"\n{'#'*60}")
        logger.info(f"BOOK {i+1}/{len(books)}")
        logger.info(f"{'#'*60}")
        stats = run_book(record, data_dir, settings)
        all_stats.append(stats)

    total_elapsed = time.monotonic() - total_start

    # ── Summary ─────────────────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info("BATCH COMPLETE — %.1f hours", total_elapsed / 3600)
    logger.info(f"{'='*60}")

    print(f"\n{'Title':<55} {'Words':>8} {'Time':>8} {'Chars':>6} {'Locs':>5} {'Objs':>5} {'Events':>6} {'Rels':>5} {'Themes':>6}")
    print("-" * 110)

    total_chars = 0
    for s in all_stats:
        if s["status"] == "ok":
            total_chars += s["characters"]
            print(f"{s['title']:<55} {s['words']:>8,} {s['elapsed_min']:>6}min "
                  f"{s['characters']:>6} {s['locations']:>5} {s['objects']:>5} "
                  f"{s['events']:>6} {s['relationships']:>5} {s['themes']:>6}")
        else:
            print(f"{s.get('title', s['id']):<55} {'—':>8} {'—':>8} {s['status']}")

    print("-" * 110)
    print(f"{'TOTAL':>55} {'':>8} {total_elapsed/3600:>6.1f}h  {total_chars:>6}")

    # Save stats
    import json
    stats_path = data_dir / "extraction_stats.json"
    stats_path.write_text(json.dumps(all_stats, indent=2))
    logger.info("Stats saved to %s", stats_path)


if __name__ == "__main__":
    main()
