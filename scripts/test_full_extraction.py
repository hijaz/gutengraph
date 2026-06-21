#!/usr/bin/env python
"""
Run full multi-phase micro-extraction on Moby Dick and write to KùzuDB.

Phases:
  1. Name extraction from ~500 windows (~500 words each)
  2. Entity enrichment (characters, locations, objects, events, symbols)
  3. Book-level attributes (themes, atmosphere, concepts, genre)
  4. Relationships, cross-entity interactions, event causality

Compares against the original 4-character extraction.
"""
from __future__ import annotations

import re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")

import kuzu
from gutengraph.config import get_settings
from gutengraph.ingestion.cleaner import clean_text
from gutengraph.ingestion.micro_extractor import micro_extract_full
from gutengraph.graph.store import get_connection, upsert_extracted_entities
from gutengraph.ingestion.catalog import BookRecord

BOOK_ID = 2701
SETTINGS = get_settings()


def delete_book_entities(book_id: int) -> None:
    """Remove all book-scoped entities for a clean re-extraction."""
    conn = get_connection()
    for table in ['Character', 'Location', 'Object', 'Event', 'Symbol']:
        try:
            conn.execute(f"MATCH (n:{table} {{gutenberg_id: $bid}}) DETACH DELETE n",
                        parameters={"bid": book_id})
        except Exception:
            pass
    for rel in ['HAS_THEME', 'SET_IN', 'EXPLORES', 'BELONGS_TO', 'HAS_ATMOSPHERE']:
        try:
            conn.execute(f"MATCH (b:Book {{gutenberg_id: $bid}})-[r:{rel}]->() DELETE r",
                        parameters={"bid": book_id})
        except Exception:
            pass


def print_graph_summary(book_id: int) -> None:
    """Print current state of the book in KùzuDB."""
    conn = get_connection()
    queries = {
        "Characters": "MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid}) RETURN COUNT(ch)",
        "Locations": "MATCH (l:Location {gutenberg_id: $bid}) RETURN COUNT(l)",
        "Objects": "MATCH (o:Object {gutenberg_id: $bid}) RETURN COUNT(o)",
        "Events": "MATCH (e:Event {gutenberg_id: $bid}) RETURN COUNT(e)",
        "Symbols": "MATCH (s:Symbol {gutenberg_id: $bid}) RETURN COUNT(s)",
        "RELATED_TO": "MATCH (a:Character)-[r:RELATED_TO]->(b:Character) WHERE a.gutenberg_id=$bid RETURN COUNT(r)",
        "INTERACTS_WITH": "MATCH (a)-[r:INTERACTS_WITH]->(b) WHERE a.id CONTAINS $suffix RETURN COUNT(r)",
        "CAUSES": "MATCH (e1:Event)-[r:CAUSES]->(e2:Event) WHERE e1.gutenberg_id=$bid RETURN COUNT(r)",
    }
    for label, q in queries.items():
        try:
            n = conn.execute(q, parameters={"bid": book_id, "suffix": f"_{book_id}"}).get_next()[0]
            print(f"  {label:<20} {n:>6,}")
        except Exception:
            print(f"  {label:<20} {'—':>6}")


def main():
    print(f"{'='*60}")
    print(f"Full Micro-Extraction Pipeline — Moby Dick (ID {BOOK_ID})")
    print(f"Model: {SETTINGS.extraction_llm_model}")
    print(f"GPU: GTX Ti, 6GB VRAM")
    print(f"{'='*60}\n")

    # ── Load & clean ─────────────────────────────────────────────────────
    txt_path = Path(SETTINGS.data_dir) / "books" / f"{BOOK_ID}.txt"
    if not txt_path.exists():
        txt_path = Path(SETTINGS.data_dir) / "books" / f"pg{BOOK_ID}.txt"

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    text = clean_text(raw)

    # Strip TOC
    ch1_matches = list(re.finditer(r"CHAPTER 1\.", text))
    if len(ch1_matches) >= 2:
        text = text[ch1_matches[1].start():]

    words = len(text.split())
    print(f"Loaded: {txt_path.name} — {words:,} words ({len(text):,} chars)")
    print(f"Estimated time: ~2–2.5 hours\n")

    record = BookRecord(
        gutenberg_id=BOOK_ID,
        title="Moby Dick; Or, The Whale",
        authors=["Melville, Herman"],
        subjects=["Whaling -- Fiction", "Sea stories"],
    )

    # ── Clear existing entities ──────────────────────────────────────────
    print("Clearing existing Moby Dick entities...")
    delete_book_entities(BOOK_ID)

    # ── Run extraction ───────────────────────────────────────────────────
    t0 = time.monotonic()
    entities = micro_extract_full(text, record,
                                  SETTINGS.extraction_ollama_url,
                                  SETTINGS.extraction_llm_model)
    elapsed = time.monotonic() - t0

    # ── Write to KùzuDB ──────────────────────────────────────────────────
    print(f"\nWriting to KùzuDB...")
    upsert_extracted_entities(entities, record)

    # ── Results ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"RESULTS — {elapsed/60:.0f} min {elapsed%60:.0f}s")
    print(f"{'='*60}")

    print(f"\nCharacters ({len(entities.characters)}):")
    for c in sorted(entities.characters, key=lambda x: x.get("role", "z")):
        print(f"  {c.get('name','?'):<30} {c.get('role','?'):<15} "
              f"{c.get('character_type','?'):<12} {c.get('motivation','?')}")

    print(f"\nLocations ({len(entities.locations)}):")
    for l in sorted(entities.locations, key=lambda x: x.get("name", "")):
        print(f"  {l.get('name','?'):<30} {l.get('type','?'):<15} {l.get('climate','?')}")

    print(f"\nObjects ({len(entities.objects)}):")
    for o in sorted(entities.objects, key=lambda x: x.get("name", "")):
        print(f"  {o.get('name','?'):<30} {o.get('type','?')}")

    print(f"\nEvents ({len(entities.events)}):")
    for e in sorted(entities.events, key=lambda x: x.get("name", "")):
        print(f"  {e.get('name','?'):<35} {e.get('type','?')}")

    print(f"\nSymbols ({len(entities.symbols)}):")
    for s in sorted(entities.symbols, key=lambda x: x.get("name", "")):
        print(f"  {s.get('name','?'):<30} {s.get('symbol_type','?')}: {s.get('represents','?')}")

    print(f"\nBook-level attributes:")
    print(f"  Themes:      {entities.themes}")
    print(f"  Atmosphere:  {entities.atmosphere}")
    print(f"  Concepts:    {entities.concepts}")
    print(f"  Genre:       {entities.genre}")
    print(f"  Time Period: {entities.time_periods}")

    print(f"\nRelationships ({len(entities.relationships)}):")
    for r in entities.relationships[:20]:
        print(f"  {r.get('from','?'):<25} --[{r.get('type','?'):<15}]--> {r.get('to','?')}")

    print(f"\nInteractions ({len(entities.interactions)}):")
    for ia in entities.interactions[:15]:
        print(f"  {ia.get('from_entity','?'):<20} ({ia.get('from_type','?')}) "
              f"--[{ia.get('type','?'):<12}]--> "
              f"{ia.get('to_entity','?'):<20} ({ia.get('to_type','?')})")

    print(f"\nCausal chains ({len(entities.causes)}):")
    for c in entities.causes[:10]:
        print(f"  {c.get('from_event','?'):<30} --causes--> {c.get('to_event','?')}")

    print(f"\nGraph summary after write:")
    print_graph_summary(BOOK_ID)

    print(f"\n{'='*60}")
    print(f"BEFORE:  4 characters (Ishmael, The Whale, Man(General), Commodore)")
    print(f"          0 locations, 0 objects, 0 events, 0 relationships")
    print(f"AFTER:   {len(entities.characters)} characters, {len(entities.locations)} locations, "
          f"{len(entities.objects)} objects")
    print(f"         {len(entities.events)} events, {len(entities.relationships)} relationships")
    print(f"         {len(entities.interactions)} interactions, {len(entities.causes)} causal chains")
    print(f"         {len(entities.themes)} themes, {len(entities.atmosphere)} atmosphere labels")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
