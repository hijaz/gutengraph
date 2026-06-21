#!/usr/bin/env python
"""
Test micro-extraction on Moby Dick vs. original extraction.

Compares gemma4 with ~350-word windows (micro-extraction) against
the original ~3000-token-per-section approach.
"""
from __future__ import annotations

import json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import httpx
import kuzu
from gutengraph.config import get_settings
from gutengraph.ingestion.cleaner import clean_text
from gutengraph.ingestion.micro_extractor import micro_extract, _split_into_windows
from gutengraph.ingestion.extractor import ExtractedEntities, _as_list
from gutengraph.graph.store import get_connection, upsert_extracted_entities
from gutengraph.ingestion.catalog import BookRecord

BOOK_ID = 2701
MAX_WINDOWS = 30  # limit for quick test (~10K words, first ~5 chapters)
SETTINGS = get_settings()


def main():
    # ── Load & clean Moby Dick ───────────────────────────────────────────
    print(f"{'='*60}")
    print(f"Micro-Extraction Test — Moby Dick (ID {BOOK_ID})")
    print(f"Model: {SETTINGS.extraction_llm_model}")
    print(f"Strategy: ~350-word windows (gemma4's proven sweet spot)")
    print(f"{'='*60}\n")

    txt_path = Path(SETTINGS.data_dir) / "books" / f"{BOOK_ID}.txt"
    if not txt_path.exists():
        txt_path = Path(SETTINGS.data_dir) / "books" / f"pg{BOOK_ID}.txt"
    text = clean_text(txt_path.read_text(encoding="utf-8", errors="replace"))

    # Strip TOC
    ch1_matches = list(re.finditer(r"CHAPTER 1\.", text))
    if len(ch1_matches) >= 2:
        text = text[ch1_matches[1].start():]

    # ── Split into windows ───────────────────────────────────────────────
    all_windows = _split_into_windows(text)
    windows = all_windows[:MAX_WINDOWS]
    total_words = sum(len(w.split()) for w in windows)

    print(f"Book: {len(text):,} chars → {len(all_windows)} total windows")
    print(f"Testing: first {len(windows)} windows → ~{total_words:,} words")
    print(f"Each window: ~350 words (gemma4's proven sweet spot)\n")

    # Only feed the first N windows worth of text to micro_extract
    truncated_text = "\n\n".join(windows)

    # ── Run micro-extraction ─────────────────────────────────────────────
    record = BookRecord(
        gutenberg_id=BOOK_ID,
        title="Moby Dick; Or, The Whale",
        authors=["Melville, Herman"],
        subjects=["Whaling -- Fiction", "Sea stories"],
    )

    t0 = time.monotonic()
    results = micro_extract(truncated_text, record,
                            SETTINGS.extraction_ollama_url,
                            SETTINGS.extraction_llm_model)
    elapsed = time.monotonic() - t0

    # ── Aggregate results ─────────────────────────────────────────────────
    all_chars: dict[str, dict] = {}
    all_locs: dict[str, dict] = {}
    all_objs: dict[str, dict] = {}
    all_events: dict[str, dict] = {}
    all_rels: list[dict] = []
    all_themes: set[str] = set()
    all_atmosphere: set[str] = set()

    for r in results:
        for c in r.characters:
            name = c.get("name", "").strip()
            if name and len(name) > 1:
                all_chars[name] = c
        for loc in r.locations:
            name = loc.get("name", "").strip()
            if name and len(name) > 1:
                all_locs[name] = loc
        for obj in r.objects:
            name = obj.get("name", "").strip()
            if name and len(name) > 1:
                all_objs[name] = obj
        for evt in r.events:
            name = evt.get("name", "").strip()
            if name and len(name) > 1:
                all_events[name] = evt
        all_rels.extend(r.relationships)
        all_themes.update(t.strip() for t in r.themes if t.strip())
        all_atmosphere.update(a.strip() for a in r.atmosphere if a.strip())

    successful_windows = sum(1 for r in results if r.characters or r.locations)

    print(f"\n{'─'*40}")
    print(f"RESULTS (first {MAX_WINDOWS} windows)")
    print(f"{'─'*40}")
    print(f"Windows processed: {len(results)} in {elapsed:.0f}s "
          f"({elapsed/len(results):.1f}s per window)")
    print(f"Windows with entities: {successful_windows}/{len(results)}")

    print(f"\nCharacters ({len(all_chars)}):")
    for name in sorted(all_chars):
        c = all_chars[name]
        print(f"  {name:<30} {c.get('role','?'):<15} {c.get('character_type','?')}")

    print(f"\nLocations ({len(all_locs)}):")
    for name in sorted(all_locs):
        loc = all_locs[name]
        print(f"  {name:<30} {loc.get('type','?')}")

    print(f"\nObjects ({len(all_objs)}):")
    for name in sorted(all_objs):
        obj = all_objs[name]
        print(f"  {name:<30} {obj.get('type','?')}")

    print(f"\nEvents ({len(all_events)}):")
    for name in sorted(all_events):
        evt = all_events[name]
        print(f"  {name:<30} {evt.get('type','?')}")

    print(f"\nRelationships ({len(all_rels)}):")
    for r in all_rels[:15]:
        print(f"  {r.get('from','?'):<25} --[{r.get('type','?'):<15}]--> {r.get('to','?')}")

    print(f"\nThemes: {sorted(all_themes)}")
    print(f"Atmosphere: {sorted(all_atmosphere)}")

    # ── Write to KùzuDB ──────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Writing to KùzuDB...")

    # Convert to ExtractedEntities format
    entities = ExtractedEntities(
        gutenberg_id=BOOK_ID,
        characters=list(all_chars.values()),
        locations=list(all_locs.values()),
        objects=list(all_objs.values()),
        events=list(all_events.values()),
        symbols=[],  # micro-extractor doesn't extract symbols
        genre=[],    # extracted separately
        atmosphere=list(all_atmosphere),
        concepts=[],
        time_periods=[],
        themes=list(all_themes),
        relationships=all_rels,
        interactions=[],
        causes=[],
    )

    try:
        upsert_extracted_entities(entities, record)
        print("Write complete.")
    except Exception as exc:
        print(f"Write failed: {exc}")

    # ── Compare with original ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("COMPARISON: Original vs. Micro-Extraction")
    print(f"{'='*60}")

    conn = get_connection()
    res = conn.execute(
        "MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid}) "
        "RETURN ch.name, ch.role, ch.character_type ORDER BY ch.name",
        parameters={"bid": BOOK_ID},
    )
    print(f"\nCharacters in KùzuDB after micro-extraction:")
    while res.has_next():
        name, role, ctype = res.get_next()
        print(f"  {name:<35} {role:<15} {ctype}")

    print(f"\n{'='*60}")
    print(f"ORIGINAL extraction had: 4 characters (Ishmael, The Whale,")
    print(f"Man (General), Commodore) — from 52 sections of 3000 tokens")
    print(f"MICRO extraction found: {len(all_chars)} characters from")
    print(f"{len(windows)} windows of ~350 words (first {MAX_WINDOWS}/{len(all_windows)} windows)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
