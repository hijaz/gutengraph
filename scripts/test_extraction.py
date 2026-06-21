#!/usr/bin/env python
"""
Test improved extraction on a single book (Moby Dick, ID 2701).

Two-stage approach:
  1. Entity Inventory — scan all sections, extract entity NAMES only
  2. Detailed Extraction — re-process each section with the full inventory,
     extracting properties and relationships with consistent naming.

Compares against the existing 4-character extraction to measure improvement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import httpx
import kuzu
from gutengraph.config import get_settings
from gutengraph.ingestion.cleaner import clean_text
from gutengraph.ingestion.chunker import split_into_sections
from gutengraph.ingestion.downloader import find_book_file
from gutengraph.ingestion.extractor import ExtractedEntities, _as_list
from gutengraph.graph.store import get_connection, upsert_extracted_entities
from gutengraph.ingestion.catalog import BookRecord

BOOK_ID = 2701
SECTION_TOKENS = 8000  # larger sections = better narrative coherence
MAX_SECTIONS = 12       # only process first N sections for quick testing
OLLAMA_TIMEOUT = 300   # seconds per LLM call

# ── Prompts ──────────────────────────────────────────────────────────────────

STAGE1_PROMPT = """\
You are a literary analyst. Given a section of a book, return ONLY valid JSON — no prose, no markdown fences.

List EVERY named entity in this text section. Be thorough:
- characters: all named persons mentioned, including minor ones
- locations: all specific places named (cities, countries, buildings, ships, regions)
- objects: significant items with story importance (weapons, documents, vessels, artifacts)
- events: significant plot occurrences (deaths, battles, meetings, voyages, discoveries)
- symbols: recurring symbolic elements

Schema:
{{
  "characters": ["name1", "name2", ...],
  "locations": ["name1", "name2", ...],
  "objects": ["name1", "name2", ...],
  "events": ["name1", "name2", ...],
  "symbols": ["name1", "name2", ...]
}}

Rules:
- Use the EXACT name the text uses (e.g. "Captain Ahab" not just "Ahab" if the text uses the full form)
- List every entity even if it appeared in previous sections — we'll deduplicate later
- If an entity type has no entries, return an empty array

Book: {title}
Author(s): {authors}

Text:
{text}"""

STAGE2_PROMPT = """\
You are a literary entity extractor. Given a section of a book AND a complete inventory of all entities in this book, return ONLY valid JSON — no prose, no markdown fences.

The entity inventory below lists EVERY character, location, object, event, and symbol that appears anywhere in this book. Use EXACTLY these names when referencing entities. Do not invent new names or use variant forms — the inventory is authoritative.

Schema:
{{
  "characters": [{{
    "name": "string (must match inventory EXACTLY)",
    "role": "protagonist|antagonist|supporting",
    "character_type": "human|supernatural|animal|creature",
    "description": "string — brief physical/personality description from the text",
    "motivation": "revenge|love|duty|ambition|survival|redemption|power|justice|curiosity|other",
    "social_class": "nobility|gentry|merchant|working|criminal|clergy|slave|outsider|other",
    "arc_type": "redemption|corruption|static|enlightenment|fall|unknown"
  }}],
  "locations": [{{
    "name": "string (must match inventory EXACTLY)",
    "type": "city|country|region|building|ship|fictional|other",
    "climate": "arctic|temperate|tropical|desert|maritime|subterranean|celestial|other"
  }}],
  "objects": [{{
    "name": "string (must match inventory EXACTLY)",
    "type": "weapon|artifact|document|vehicle|food|currency|clothing|natural|other",
    "description": "string"
  }}],
  "events": [{{
    "name": "string (must match inventory EXACTLY)",
    "type": "battle|death|birth|marriage|journey|meeting|betrayal|discovery|haunting|ritual|transformation|other",
    "description": "string"
  }}],
  "symbols": [{{
    "name": "string (must match inventory EXACTLY)",
    "symbol_type": "natural|object|color|animal|number|place|person|other",
    "represents": "string"
  }}],
  "genre": ["string"],
  "atmosphere": ["string"],
  "concepts": ["string"],
  "time_periods": ["string"],
  "themes": ["string"],
  "relationships": [{{"from": "string (from inventory)", "to": "string (from inventory)", "type": "string"}}],
  "interactions": [{{
    "from_entity": "string (from inventory)",
    "from_type": "Character|Location|Object|Event|Symbol",
    "to_entity": "string (from inventory)",
    "to_type": "Character|Location|Object|Event|Symbol",
    "type": "string"
  }}],
  "causes": [{{"from_event": "string (from inventory)", "to_event": "string (from inventory)", "description": "string"}}]
}}

Rules:
- ALL entity names MUST come from the inventory below — do not invent or vary names
- Only describe entities that appear in THIS section
- If an entity is not mentioned in this section, omit it
- Use "unknown" for any field you cannot determine from this section

Book: {title}
Author(s): {authors}

ENTITY INVENTORY (use these exact names):
{inventory}

Text:
{text}"""


def call_ollama(prompt: str, ollama_url: str, model: str, timeout: int = OLLAMA_TIMEOUT) -> dict:
    """Call Ollama with JSON mode, return parsed dict. Returns {} on any failure."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{ollama_url}/api/generate", json=payload)
            response.raise_for_status()
            return json.loads(response.json().get("response", "{}"))
    except Exception as exc:
        print(f"  ✗ Ollama call failed: {exc}")
        return {}


def deduplicate_entities(all_section_entities: list[dict]) -> dict[str, list[str]]:
    """Merge entity names across all sections, deduplicating by lowercase match."""
    seen: dict[str, set[str]] = {
        "characters": set(),
        "locations": set(),
        "objects": set(),
        "events": set(),
        "symbols": set(),
    }

    for section_entities in all_section_entities:
        for key in seen:
            names = _as_list(section_entities.get(key, []))
            for name in names:
                name = name.strip()
                if name and len(name) > 1:  # skip empty/single-char
                    seen[key].add(name)

    return {k: sorted(v) for k, v in seen.items()}


def format_inventory(inventory: dict[str, list[str]]) -> str:
    """Format the entity inventory for inclusion in the Stage 2 prompt."""
    lines = []
    for category in ["characters", "locations", "objects", "events", "symbols"]:
        items = inventory.get(category, [])
        lines.append(f"{category.capitalize()}:")
        for item in items:
            lines.append(f"  - {item}")
        if not items:
            lines.append(f"  (none)")
        lines.append("")
    return "\n".join(lines)


def delete_book_from_graph(book_id: int) -> None:
    """Remove all book-scoped entities and edges for a specific book from KùzuDB."""
    conn = get_connection()

    # Book-scoped node types
    scoped_tables = ["Character", "Location", "Object", "Event", "Symbol"]

    for table in scoped_tables:
        try:
            conn.execute(f"MATCH (n:{table} {{gutenberg_id: $bid}}) DETACH DELETE n",
                        parameters={"bid": book_id})
        except Exception as e:
            print(f"  Warning deleting {table}: {e}")

    # Also delete edges from shared nodes to this book
    edge_rels = ["HAS_THEME", "SET_IN", "EXPLORES", "BELONGS_TO", "HAS_ATMOSPHERE"]
    for rel in edge_rels:
        try:
            conn.execute(
                f"MATCH (b:Book {{gutenberg_id: $bid}})-[r:{rel}]->() DELETE r",
                parameters={"bid": book_id})
        except Exception:
            pass

    print(f"  Deleted all entities for book {book_id}")


def main():
    settings = get_settings()
    data_dir = Path(settings.data_dir)
    ollama_url = settings.extraction_ollama_url
    model = settings.extraction_llm_model

    # ── Load Moby Dick ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Improved Extraction Test — Book {BOOK_ID}")
    print(f"Model: {model}  |  Section size: {SECTION_TOKENS} tokens")
    print(f"{'='*60}")

    txt_path = find_book_file(BOOK_ID, data_dir / "books")
    if not txt_path:
        print(f"✗ Book {BOOK_ID} not found in {data_dir / 'books'}")
        sys.exit(1)

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    text = clean_text(raw)

    # Strip table of contents + front matter.
    # Gutenberg texts include a TOC listing all chapters before the narrative.
    # Find where CHAPTER 1 actually starts (second occurrence — first is in TOC).
    # For Moby Dick specifically: the narrative begins at "CHAPTER 1. Loomings."
    import re
    ch1_matches = list(re.finditer(r"CHAPTER 1\.", text))
    if len(ch1_matches) >= 2:
        text = text[ch1_matches[1].start():]
        print(f"Stripped TOC: {len(text):,} chars remaining (removed {ch1_matches[1].start():,} chars of front matter)")
    elif len(ch1_matches) == 1:
        text = text[ch1_matches[0].start():]

    print(f"Loaded: {txt_path}")
    print(f"Cleaned text: {len(text):,} chars")

    # Create a minimal BookRecord for the prompts
    record = BookRecord(
        gutenberg_id=BOOK_ID,
        title="Moby Dick; Or, The Whale",
        authors=["Melville, Herman"],
        subjects=["Whaling -- Fiction", "Sea stories"],
    )

    # ── Split into sections ──────────────────────────────────────────────────
    sections = split_into_sections(text, SECTION_TOKENS)
    full_count = len(sections)
    sections = sections[:MAX_SECTIONS]
    print(f"Sections: {len(sections)}/{full_count} (at {SECTION_TOKENS:,} tokens each)\n")

    # ── Stage 1: Entity Inventory ────────────────────────────────────────────
    print("─" * 40)
    print("STAGE 1: Entity Inventory (name extraction only)")
    print("─" * 40)

    all_entities: list[dict] = []
    for i, section in enumerate(sections):
        prompt = STAGE1_PROMPT.format(
            title=record.title,
            authors=", ".join(record.authors),
            text=section,
        )
        print(f"  Section {i+1}/{len(sections)}  ({len(section.split()):,} words) ...", end=" ", flush=True)
        result = call_ollama(prompt, ollama_url, model)
        n_chars = len(_as_list(result.get("characters", [])))
        n_locs = len(_as_list(result.get("locations", [])))
        n_objs = len(_as_list(result.get("objects", [])))
        print(f"{n_chars} chars, {n_locs} locs, {n_objs} objs")
        all_entities.append(result)

    inventory = deduplicate_entities(all_entities)
    print(f"\n  Consolidated inventory:")
    for cat, names in inventory.items():
        print(f"    {cat}: {len(names)} — {names[:8]}{'...' if len(names) > 8 else ''}")

    # ── Stage 2: Detailed Extraction ─────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("STAGE 2: Detailed Extraction (with inventory)")
    print("─" * 40)

    inventory_text = format_inventory(inventory)

    for i, section in enumerate(sections):
        prompt = STAGE2_PROMPT.format(
            title=record.title,
            authors=", ".join(record.authors),
            inventory=inventory_text,
            text=section,
        )
        print(f"  Section {i+1}/{len(sections)}  ({len(section.split()):,} words) ...", end=" ", flush=True)
        result = call_ollama(prompt, ollama_url, model)

        # Convert to ExtractedEntities and write to KùzuDB
        entities = ExtractedEntities(
            gutenberg_id=BOOK_ID,
            characters=result.get("characters", []),
            locations=result.get("locations", []),
            objects=result.get("objects", []),
            events=result.get("events", []),
            symbols=result.get("symbols", []),
            genre=_as_list(result.get("genre", [])),
            atmosphere=_as_list(result.get("atmosphere", [])),
            concepts=_as_list(result.get("concepts", [])),
            time_periods=_as_list(result.get("time_periods", [])),
            themes=_as_list(result.get("themes", [])),
            relationships=result.get("relationships", []),
            interactions=result.get("interactions", []),
            causes=result.get("causes", []),
        )

        n_chars = len(entities.characters)
        n_rels = len(entities.relationships)
        n_iact = len(entities.interactions)
        print(f"{n_chars} chars, {n_rels} rels, {n_iact} interactions")

        try:
            record_for_upsert = BookRecord(
                gutenberg_id=BOOK_ID,
                title="Moby Dick; Or, The Whale",
                authors=["Melville, Herman"],
                subjects=["Whaling -- Fiction", "Sea stories"],
            )
            upsert_extracted_entities(entities, record_for_upsert)
        except Exception as exc:
            print(f"    ✗ Write failed: {exc}")

    # ── Print results ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")

    conn = get_connection()

    print("\nCharacters extracted:")
    res = conn.execute(
        "MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid}) "
        "RETURN ch.name, ch.role, ch.character_type, ch.motivation, ch.social_class "
        "ORDER BY ch.role, ch.name",
        parameters={"bid": BOOK_ID},
    )
    chars = []
    while res.has_next():
        chars.append(res.get_next())
    for name, role, ctype, motiv, sclass in chars:
        print(f"  {name:<35} {role:<15} {ctype:<12} {motiv:<12} {sclass}")

    print(f"\nLocations:")
    res = conn.execute(
        "MATCH (l:Location {gutenberg_id: $bid}) RETURN l.name, l.location_type, l.climate",
        parameters={"bid": BOOK_ID},
    )
    while res.has_next():
        r = res.get_next()
        print(f"  {r[0]:<35} {r[1]:<15} {r[2]}")

    print(f"\nRelationships (sample):")
    res = conn.execute(
        "MATCH (a:Character)-[r:RELATED_TO]->(b:Character) "
        "WHERE a.gutenberg_id = $bid "
        "RETURN a.name, r.relationship_type, b.name LIMIT 15",
        parameters={"bid": BOOK_ID},
    )
    while res.has_next():
        r = res.get_next()
        print(f"  {r[0]:<25} --[{r[1]:<20}]--> {r[2]}")

    print(f"\nCross-entity interactions (sample):")
    res = conn.execute(
        "MATCH (a)-[r:INTERACTS_WITH]->(b) "
        "WHERE a.id CONTAINS $suffix OR b.id CONTAINS $suffix "
        "RETURN labels(a)[0], a.name, r.interaction_type, labels(b)[0], b.name LIMIT 15",
        parameters={"suffix": f"_{BOOK_ID}"},
    )
    while res.has_next():
        r = res.get_next()
        print(f"  {r[0]}:{r[1][:25]}  --[{r[2]:<15}]-->  {r[3]}:{r[4][:25]}")

    print(f"\nThemes:")
    res = conn.execute(
        "MATCH (b:Book {gutenberg_id: $bid})-[:HAS_THEME]->(t:Theme) RETURN t.label",
        parameters={"bid": BOOK_ID},
    )
    while res.has_next():
        print(f"  - {res.get_next()[0]}")

    print(f"\nConcepts:")
    res = conn.execute(
        "MATCH (b:Book {gutenberg_id: $bid})-[:EXPLORES]->(c:Concept) RETURN c.name",
        parameters={"bid": BOOK_ID},
    )
    while res.has_next():
        print(f"  - {res.get_next()[0]}")


if __name__ == "__main__":
    main()
