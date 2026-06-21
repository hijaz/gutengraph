"""
Micro-extraction harness for small models.

Multi-phase design to maximize throughput on a single consumer GPU:

  Phase 1 — Name Extraction: ~500-word windows, extracts entity NAMES only
            (people, places, objects, events, symbols). Fast: ~8s/window.

  Phase 2 — Entity Enrichment: one call per unique entity, extracts detailed
            attributes (role, type, description, motivation, climate, etc.)

  Phase 3 — Book-Level Attributes: scans larger chunks (~2000 words) for
            themes, atmosphere, concepts, genre, time periods. Aggregated
            across chunks.

  Phase 4 — Relationships: uses entity inventory + ~1500-word text windows
            to find character-character, cross-entity, and event-causal
            relationships between known entities.

Total for a 200K-word book: ~2 hours on a GTX Ti.
"""
from __future__ import annotations

import json
import logging
import re as _re
from collections import defaultdict
from dataclasses import dataclass, field

import httpx

from gutengraph.ingestion.catalog import BookRecord
from gutengraph.ingestion.extractor import ExtractedEntities

logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────────────

NAME_WINDOW_WORDS = 500
REL_WINDOW_WORDS = 1500
BOOK_WINDOW_WORDS = 2000
OVERLAP_WORDS = 40
FREQ_THRESHOLD = 3  # min windows for a name to be considered a real entity


# ══════════════════════════════════════════════════════════════════════════════
# Prompts
# ══════════════════════════════════════════════════════════════════════════════

_NAME_PROMPT = """\
List all named entities in this text. Return ONLY valid JSON.

{{
  "people": ["exact name from text"],
  "places": ["exact name from text"],
  "objects": ["exact name from text"],
  "events": ["exact name from text"],
  "symbols": ["exact name from text"]
}}

Rules:
- Use the EXACT name as written — do not paraphrase or generalize
- symbols: recurring literary symbols only (e.g. "the white whale", "the green light")
- Only list what appears in this specific text
- Empty array if none found
- Be thorough: include even briefly mentioned entities

Text:
{text}"""

_ENRICH_CHARACTER = """\
Given information about a character from a book, describe them. Return ONLY valid JSON.

{{
  "name": "exact name",
  "role": "protagonist|antagonist|supporting",
  "character_type": "human|supernatural|animal|creature",
  "description": "brief physical/personality description from the evidence",
  "motivation": "revenge|love|duty|ambition|survival|redemption|power|justice|curiosity|other",
  "social_class": "nobility|gentry|merchant|working|criminal|clergy|slave|outsider|other",
  "arc_type": "redemption|corruption|static|enlightenment|fall|unknown"
}}

Book: {title}
Author: {authors}

Evidence (sentences mentioning this character):
{evidence}"""

_ENRICH_LOCATION = """\
Given information about a location from a book, describe it. Return ONLY valid JSON.

{{
  "name": "exact name",
  "type": "city|country|region|building|ship|fictional|other",
  "climate": "arctic|temperate|tropical|desert|maritime|subterranean|celestial|other"
}}

Book: {title}

Evidence (sentences mentioning this location):
{evidence}"""

_ENRICH_OBJECT = """\
Given information about an object from a book, describe it. Return ONLY valid JSON.

{{
  "name": "exact name",
  "type": "weapon|artifact|document|vehicle|food|currency|clothing|tool|vessel|natural|other",
  "description": "brief description from the evidence"
}}

Book: {title}

Evidence (sentences mentioning this object):
{evidence}"""

_ENRICH_EVENT = """\
Given information about an event from a book, describe it. Return ONLY valid JSON.

{{
  "name": "exact name",
  "type": "battle|death|birth|marriage|journey|meeting|betrayal|discovery|haunting|ritual|transformation|other",
  "description": "brief description from the evidence"
}}

Book: {title}

Evidence (sentences mentioning this event):
{evidence}"""

_ENRICH_SYMBOL = """\
Given information about a symbol from a book, describe what it represents. Return ONLY valid JSON.

{{
  "name": "exact name",
  "symbol_type": "natural|object|color|animal|number|place|person|other",
  "represents": "what this symbol represents in the story"
}}

Book: {title}

Evidence (sentences mentioning this symbol):
{evidence}"""

_BOOK_ATTRIBUTES = """\
Given a section of a book, identify its literary attributes. Return ONLY valid JSON.

{{
  "themes": ["theme1", "theme2"],
  "atmosphere": ["mood1", "mood2"],
  "concepts": ["concept1", "concept2"],
  "genre": ["genre1"],
  "time_periods": ["period1"]
}}

Rules:
- themes: 2-4 items — what the text is about (e.g. "revenge", "obsession", "class")
- atmosphere: 2-4 items — sensory/emotional qualities (e.g. "dread", "isolation", "grandeur")
- concepts: 2-4 abstract ideas explored (e.g. "mortality", "freedom", "identity")
- genre: 1-2 narrative genres (e.g. "Gothic Horror", "Maritime Adventure")
- time_periods: when the story is SET, not when written (e.g. "Victorian England")
- Empty arrays for categories not evident from this section

Book: {title}
Author: {authors}

Text:
{text}"""

_RELATIONSHIPS_PROMPT = """\
Given a list of characters from a book, identify relationships between them that appear in the text below. Return ONLY valid JSON.

{{
  "relationships": [{{"from": "exact name from inventory", "to": "exact name from inventory", "type": "ally|enemy|friend|family|crew|captain_of|hunts|loves|mentor|rivalry|serves|owns"}}]
}}

Rules:
- Both "from" and "to" MUST be names from the character inventory below
- Only return relationships evident in this specific text
- Empty array if no relationships found
- Use the EXACT names from the inventory

Character inventory:
{chars}

Text:
{text}"""

_INTERACTIONS_PROMPT = """\
Given entity inventories from a book, identify cross-entity interactions in the text below. Return ONLY valid JSON.

{{
  "interactions": [{{"from_entity": "name", "from_type": "Character|Location|Object|Event|Symbol", "to_entity": "name", "to_type": "Character|Location|Object|Event|Symbol", "type": "uses|witnesses|causes|occurs_at|contains|destroys|creates|owns|visits"}}]
}}

Rules:
- from_entity and to_entity MUST be names from the inventories below
- from_type and to_type MUST match the category the name is listed under
- Do NOT create Character→Character interactions (those are relationships)
- Only return interactions evident in this specific text
- Empty array if none found

{inventory}

Text:
{text}"""

_CAUSES_PROMPT = """\
Given a list of events from a book, identify causal chains in the text below. Return ONLY valid JSON.

{{
  "causes": [{{"from_event": "exact name from inventory", "to_event": "exact name from inventory", "description": "how the first event causes the second"}}]
}}

Rules:
- Both from_event and to_event MUST be names from the event inventory below
- Only return causal relationships evident in this specific text
- Empty array if none found

Event inventory:
{events}

Text:
{text}"""


# ══════════════════════════════════════════════════════════════════════════════
# Dataclasses
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class NameResult:
    window_idx: int
    people: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _split_into_windows(text: str, target_words: int,
                        overlap_words: int = OVERLAP_WORDS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []
    windows: list[str] = []
    current: list[str] = []
    current_words = 0
    for para in paragraphs:
        para_words = len(para.split())
        if current_words + para_words > target_words and current:
            windows.append("\n\n".join(current))
            overlap = []
            overlap_w = 0
            for p in reversed(current):
                pw = len(p.split())
                if overlap_w + pw > overlap_words:
                    break
                overlap.insert(0, p)
                overlap_w += pw
            current = overlap
            current_words = overlap_w
        current.append(para)
        current_words += para_words
    if current:
        windows.append("\n\n".join(current))
    return windows


def _call_ollama(prompt: str, client: httpx.Client, ollama_url: str,
                 model: str, timeout: int = 120) -> dict:
    try:
        resp = client.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "format": "json", "options": {"temperature": 0}},
            timeout=timeout)
        resp.raise_for_status()
        return json.loads(resp.json().get("response", "{}"))
    except Exception as exc:
        logger.debug("Ollama call failed: %s", exc)
        return {}


def _as_str_list(val: object) -> list[str]:
    if isinstance(val, list):
        result = []
        for item in val:
            if isinstance(item, str):
                result.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name", "")
                if name:
                    result.append(str(name).strip())
        return [r for r in result if r and len(r) > 1]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _gather_context(name: str, text: str, max_sentences: int = 15) -> str:
    sentences = _re.split(r'(?<=[.!?])\s+', text)
    matches = [s for s in sentences if name in s]
    return " ".join(matches[:max_sentences])


def _freq_filter(name_results: list[NameResult],
                 min_frequency: int = FREQ_THRESHOLD) -> dict:
    """Filter extracted names by cross-window frequency and heuristics."""
    people_freq: dict[str, int] = defaultdict(int)
    places_freq: dict[str, int] = defaultdict(int)
    objects_freq: dict[str, int] = defaultdict(int)
    events_freq: dict[str, int] = defaultdict(int)
    symbols_freq: dict[str, int] = defaultdict(int)

    for nr in name_results:
        for name in set(nr.people):
            if name.strip():
                people_freq[name.strip()] += 1
        for name in set(nr.places):
            if name.strip():
                places_freq[name.strip()] += 1
        for name in set(nr.objects):
            if name.strip() and len(name.strip()) > 2:
                objects_freq[name.strip()] += 1
        for name in set(nr.events):
            if name.strip() and len(name.strip()) > 3:
                events_freq[name.strip()] += 1
        for name in set(nr.symbols):
            if name.strip() and len(name.strip()) > 2:
                symbols_freq[name.strip()] += 1

    _generic_words = {
        'harpooneer', 'landlord', 'captain', 'sailor', 'stranger',
        'savage', 'crew', 'man', 'men', 'boy', 'girl', 'woman',
        'mother', 'father', 'stepmother', 'wife', 'husband',
        'surgeon', 'doctor', 'lawyer', 'merchant', 'police', 'officer',
        'carpenter', 'blacksmith', 'cook', 'steward', 'mate',
        'devil', 'god', 'angel', 'ghost', 'monster', 'narrator',
    }

    def _is_generic(name: str) -> bool:
        lower = name.lower().strip()
        if name[0].islower():
            return True
        if lower in _generic_words:
            return True
        if lower.startswith('the ') or lower.startswith('a ') or lower.startswith('an '):
            return True
        return False

    def _filter(freq: dict, threshold: int) -> set[str]:
        return {n for n, f in freq.items() if f >= threshold and not _is_generic(n)}

    dropped = [(n, f) for n, f in sorted(people_freq.items(), key=lambda x: -x[1])
               if _is_generic(n) or people_freq[n] < min_frequency]

    return {
        "people": _filter(people_freq, min_frequency),
        "places": _filter(places_freq, max(2, min_frequency - 1)),
        "objects": _filter(objects_freq, 2),
        "events": _filter(events_freq, 2),
        "symbols": _filter(symbols_freq, 2),
        "dropped": dropped,
        "frequencies": {
            "people": dict(people_freq),
            "places": dict(places_freq),
            "objects": dict(objects_freq),
            "events": dict(events_freq),
            "symbols": dict(symbols_freq),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1: Name Extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_names_from_window(window: str, client: httpx.Client,
                              ollama_url: str, model: str,
                              timeout: int = 120) -> NameResult:
    prompt = _NAME_PROMPT.format(text=window)
    data = _call_ollama(prompt, client, ollama_url, model, timeout)
    return NameResult(
        window_idx=-1,
        people=_as_str_list(data.get("people", [])),
        places=_as_str_list(data.get("places", [])),
        objects=_as_str_list(data.get("objects", [])),
        events=_as_str_list(data.get("events", [])),
        symbols=_as_str_list(data.get("symbols", [])),
    )


def extract_names(text: str, ollama_url: str, model: str,
                  window_words: int = NAME_WINDOW_WORDS) -> list[NameResult]:
    windows = _split_into_windows(text, window_words)
    logger.info("Phase 1: %d windows at ~%d words each", len(windows), window_words)
    results: list[NameResult] = []
    with httpx.Client(timeout=150) as client:
        for i, window in enumerate(windows):
            if i % 25 == 0:
                logger.info("  Window %d/%d", i + 1, len(windows))
            result = extract_names_from_window(window, client, ollama_url, model)
            result.window_idx = i
            results.append(result)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2: Entity Enrichment
# ══════════════════════════════════════════════════════════════════════════════

def enrich_entities(entity_type: str, names: set[str], text: str,
                    record: BookRecord, client: httpx.Client,
                    ollama_url: str, model: str) -> list[dict]:
    """Enrich one entity type. Returns list of dicts with attributes."""
    if not names:
        return []

    prompts = {
        "character": _ENRICH_CHARACTER,
        "location": _ENRICH_LOCATION,
        "object": _ENRICH_OBJECT,
        "event": _ENRICH_EVENT,
        "symbol": _ENRICH_SYMBOL,
    }
    prompt_tmpl = prompts[entity_type]
    label = {"character": "Character", "location": "Location", "object": "Object",
             "event": "Event", "symbol": "Symbol"}[entity_type]

    logger.info("Phase 2: enriching %d %ss", len(names), entity_type)
    results: list[dict] = []

    for i, name in enumerate(sorted(names)):
        if i % 15 == 0:
            logger.info("  %s %d/%d", label, i + 1, len(names))
        evidence = _gather_context(name, text)
        prompt = prompt_tmpl.format(
            title=record.title,
            authors=", ".join(record.authors) or "Unknown",
            evidence=evidence if evidence else f"Name: {name}",
        )
        data = _call_ollama(prompt, client, ollama_url, model)
        data["name"] = name
        results.append(data)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3: Book-Level Attributes
# ══════════════════════════════════════════════════════════════════════════════

def extract_book_attributes(text: str, record: BookRecord,
                            ollama_url: str, model: str) -> dict:
    """Extract themes, atmosphere, concepts, genre, time_periods from larger chunks."""
    windows = _split_into_windows(text, BOOK_WINDOW_WORDS)
    # Sample: first, middle, last chunks (book-level attributes don't need full coverage)
    sample_indices = [0, len(windows) // 3, 2 * len(windows) // 3, len(windows) - 1]
    sample_windows = [windows[i] for i in sample_indices if i < len(windows)]

    logger.info("Phase 3: book-level attributes from %d sampled chunks", len(sample_windows))

    all_themes: set[str] = set()
    all_atmosphere: set[str] = set()
    all_concepts: set[str] = set()
    all_genre: set[str] = set()
    all_periods: set[str] = set()

    with httpx.Client(timeout=150) as client:
        for i, window in enumerate(sample_windows):
            prompt = _BOOK_ATTRIBUTES.format(
                title=record.title,
                authors=", ".join(record.authors) or "Unknown",
                text=window,
            )
            data = _call_ollama(prompt, client, ollama_url, model)
            all_themes.update(t.strip().lower() for t in _as_str_list(data.get("themes", [])) if t.strip())
            all_atmosphere.update(a.strip().lower() for a in _as_str_list(data.get("atmosphere", [])) if a.strip())
            all_concepts.update(c.strip().lower() for c in _as_str_list(data.get("concepts", [])) if c.strip())
            all_genre.update(g.strip() for g in _as_str_list(data.get("genre", [])) if g.strip())
            all_periods.update(p.strip() for p in _as_str_list(data.get("time_periods", [])) if p.strip())

    return {
        "themes": sorted(all_themes),
        "atmosphere": sorted(all_atmosphere),
        "concepts": sorted(all_concepts),
        "genre": sorted(all_genre),
        "time_periods": sorted(all_periods),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Phase 4: Relationships, Interactions, and Causality
# ══════════════════════════════════════════════════════════════════════════════

def _dedup_list_of_dicts(items: list[dict], key_fields: list[str]) -> list[dict]:
    seen = set()
    result = []
    for item in items:
        key = tuple(str(item.get(f, "")) for f in key_fields)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def extract_relationships(text: str, characters: set[str],
                          ollama_url: str, model: str) -> list[dict]:
    """Find character-to-character relationships using entity inventory + text windows."""
    if len(characters) < 2:
        return []

    char_list = "\n".join(f"  - {c}" for c in sorted(characters))
    # Use larger windows since the entity inventory provides context
    windows = _split_into_windows(text, REL_WINDOW_WORDS)
    # Sample: every 5th window (relationships are sparse, full scan is expensive)
    sample = windows[::5]

    logger.info("Phase 4a: relationships across %d sampled windows", len(sample))
    all_rels: list[dict] = []

    with httpx.Client(timeout=150) as client:
        for i, window in enumerate(sample):
            if i % 10 == 0:
                logger.info("  Window %d/%d", i + 1, len(sample))
            prompt = _RELATIONSHIPS_PROMPT.format(chars=char_list, text=window)
            data = _call_ollama(prompt, client, ollama_url, model)
            rels = data.get("relationships", [])
            if isinstance(rels, list):
                for r in rels:
                    if isinstance(r, dict) and r.get("from") and r.get("to"):
                        all_rels.append(r)

    return _dedup_list_of_dicts(all_rels, ["from", "to", "type"])


def extract_interactions(text: str, filtered: dict,
                         ollama_url: str, model: str) -> list[dict]:
    """Find cross-entity interactions (Character↔Object, Event↔Location, etc.)."""
    # Build compact inventory
    parts = []
    for cat, label in [("people", "Characters"), ("places", "Locations"),
                        ("objects", "Objects"), ("events", "Events"),
                        ("symbols", "Symbols")]:
        names = sorted(filtered.get(cat, set()))
        if names:
            parts.append(f"{label}: {', '.join(names[:30])}")
    inventory = "\n".join(parts)

    if not parts:
        return []

    windows = _split_into_windows(text, REL_WINDOW_WORDS)
    sample = windows[::5]

    logger.info("Phase 4b: interactions across %d sampled windows", len(sample))
    all_iacts: list[dict] = []

    with httpx.Client(timeout=150) as client:
        for i, window in enumerate(sample):
            if i % 10 == 0:
                logger.info("  Window %d/%d", i + 1, len(sample))
            prompt = _INTERACTIONS_PROMPT.format(inventory=inventory, text=window)
            data = _call_ollama(prompt, client, ollama_url, model)
            iacts = data.get("interactions", [])
            if isinstance(iacts, list):
                for iact in iacts:
                    if isinstance(iact, dict) and iact.get("from_entity") and iact.get("to_entity"):
                        all_iacts.append(iact)

    return _dedup_list_of_dicts(all_iacts, ["from_entity", "to_entity", "type"])


def extract_causes(text: str, events: set[str],
                   ollama_url: str, model: str) -> list[dict]:
    """Find event-to-event causal chains."""
    if len(events) < 2:
        return []

    event_list = "\n".join(f"  - {e}" for e in sorted(events))
    windows = _split_into_windows(text, REL_WINDOW_WORDS)
    sample = windows[::5]

    logger.info("Phase 4c: causality across %d sampled windows", len(sample))
    all_causes: list[dict] = []

    with httpx.Client(timeout=150) as client:
        for i, window in enumerate(sample):
            if i % 10 == 0:
                logger.info("  Window %d/%d", i + 1, len(sample))
            prompt = _CAUSES_PROMPT.format(events=event_list, text=window)
            data = _call_ollama(prompt, client, ollama_url, model)
            causes = data.get("causes", [])
            if isinstance(causes, list):
                for c in causes:
                    if isinstance(c, dict) and c.get("from_event") and c.get("to_event"):
                        all_causes.append(c)

    return _dedup_list_of_dicts(all_causes, ["from_event", "to_event"])


# ══════════════════════════════════════════════════════════════════════════════
# Full Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def micro_extract_full(text: str, record: BookRecord,
                       ollama_url: str, model: str) -> ExtractedEntities:
    """
    Run the complete multi-phase micro-extraction pipeline over a book.

    Returns an ExtractedEntities ready for upsert_extracted_entities().
    """
    gid = record.gutenberg_id

    # ── Phase 1: Name extraction ─────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("Book %d — Phase 1: Name extraction", gid)
    name_results = extract_names(text, ollama_url, model)

    # ── Filter by frequency ──────────────────────────────────────────────
    filtered = _freq_filter(name_results)
    chars = filtered["people"]
    locs = filtered["places"]
    objs = filtered["objects"]
    evts = filtered["events"]
    syms = filtered["symbols"]
    dropped = filtered["dropped"]

    logger.info("Filtered: %d→%d chars, %d places, %d objects, %d events, %d symbols",
                len(filtered["frequencies"]["people"]), len(chars),
                len(locs), len(objs), len(evts), len(syms))
    if dropped:
        logger.info("Dropped (top 10): %s",
                    [(n, f) for n, f in dropped[:10]])

    # ── Phase 2: Entity enrichment ───────────────────────────────────────
    enriched_chars: list[dict] = []
    enriched_locs: list[dict] = []
    enriched_objs: list[dict] = []
    enriched_evts: list[dict] = []
    enriched_syms: list[dict] = []

    with httpx.Client(timeout=150) as client:
        enriched_chars = enrich_entities("character", chars, text, record, client, ollama_url, model)
        enriched_locs = enrich_entities("location", locs, text, record, client, ollama_url, model)
        enriched_objs = enrich_entities("object", objs, text, record, client, ollama_url, model)
        enriched_evts = enrich_entities("event", evts, text, record, client, ollama_url, model)
        enriched_syms = enrich_entities("symbol", syms, text, record, client, ollama_url, model)

    # ── Phase 3: Book-level attributes ────────────────────────────────────
    book_attrs = extract_book_attributes(text, record, ollama_url, model)
    logger.info("Phase 3: %d themes, %d atmosphere, %d concepts, %d genres, %d periods",
                len(book_attrs["themes"]), len(book_attrs["atmosphere"]),
                len(book_attrs["concepts"]), len(book_attrs["genre"]),
                len(book_attrs["time_periods"]))

    # ── Phase 4: Relationships, interactions, causality ──────────────────
    relationships = extract_relationships(text, chars, ollama_url, model)
    interactions = extract_interactions(text, filtered, ollama_url, model)
    causes = extract_causes(text, evts, ollama_url, model)
    logger.info("Phase 4: %d relationships, %d interactions, %d causal chains",
                len(relationships), len(interactions), len(causes))

    # ── Assemble ─────────────────────────────────────────────────────────
    return ExtractedEntities(
        gutenberg_id=gid,
        characters=enriched_chars,
        locations=enriched_locs,
        objects=enriched_objs,
        events=enriched_evts,
        symbols=enriched_syms,
        genre=book_attrs["genre"],
        atmosphere=book_attrs["atmosphere"],
        concepts=book_attrs["concepts"],
        time_periods=book_attrs["time_periods"],
        themes=book_attrs["themes"],
        relationships=relationships,
        interactions=interactions,
        causes=causes,
    )
