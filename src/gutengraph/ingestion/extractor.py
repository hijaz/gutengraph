from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import httpx

from gutengraph.ingestion.catalog import BookRecord

logger = logging.getLogger(__name__)


def _as_list(val: object) -> list:
    """Coerce string-or-list to list. Gemma4 sometimes returns a bare string for array fields."""
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []

_PROMPT = """\
You are a literary entity extractor. Given a section of a book, return ONLY valid JSON — no prose, no markdown fences.

Schema:
{{
  "characters": [{{
    "name": "string",
    "role": "protagonist|antagonist|supporting",
    "character_type": "human|supernatural|animal|creature",
    "description": "string",
    "motivation": "revenge|love|duty|ambition|survival|redemption|power|justice|curiosity|other",
    "social_class": "nobility|gentry|merchant|working|criminal|clergy|slave|outsider|other",
    "arc_type": "redemption|corruption|static|enlightenment|fall|unknown"
  }}],
  "locations": [{{
    "name": "string",
    "type": "city|country|region|building|ship|fictional|other",
    "climate": "arctic|temperate|tropical|desert|maritime|subterranean|celestial|other"
  }}],
  "objects": [{{
    "name": "string",
    "type": "weapon|artifact|document|vehicle|food|currency|clothing|natural|other",
    "description": "string"
  }}],
  "events": [{{
    "name": "string",
    "type": "battle|death|birth|marriage|journey|meeting|betrayal|discovery|haunting|ritual|transformation|other",
    "description": "string"
  }}],
  "symbols": [{{
    "name": "string",
    "symbol_type": "natural|object|color|animal|number|place|person|other",
    "represents": "string"
  }}],
  "genre":        ["string"],
  "atmosphere":   ["string"],
  "concepts":     ["string"],
  "time_periods": ["string"],
  "themes":       ["string"],
  "relationships": [{{"from": "string", "to": "string", "type": "string"}}],
  "interactions":  [{{
    "from_entity": "string",
    "from_type": "Character|Location|Object|Event|Symbol",
    "to_entity": "string",
    "to_type": "Character|Location|Object|Event|Symbol",
    "type": "string"
  }}],
  "causes": [{{"from_event": "string", "to_event": "string", "description": "string"}}]
}}

Rules:
- All arrays may be empty — never return null
- character_type: "supernatural" for ghosts, demons, gods, monsters; "animal" for animals with story agency; "creature" for hybrids
- motivation/social_class/arc_type: use "unknown" if unclear from this section
- locations: include climate; "maritime" for sea/ocean settings, "subterranean" for caves/underground
- objects: significant items only, 3–5 max
- events: significant plot events only, 3–5 max
- symbols: recurring literary symbols only, 2–4 max (e.g. "the white whale", "the green light")
- genre: 1–2 items — the narrative genre (e.g. "Gothic Horror", "Maritime Adventure", "Social Comedy", "Supernatural Fiction")
- atmosphere: 2–4 items — sensory/emotional qualities (e.g. "isolation", "dread", "confinement", "coldness", "grandeur", "decay")
- concepts: 2–4 abstract driving ideas (e.g. "revenge", "honor", "identity", "mortality", "freedom")
- time_periods: 1 item — when the story is SET, not when written (e.g. "Victorian England", "Ancient Greece", "American Civil War era")
- themes: 2–4 items
- relationships: character-to-character only (not cross-entity)
- interactions: cross-entity only — do NOT repeat character-to-character here; reference only entities listed above
- causes: event-to-event causality only, 2–3 max; reference only events listed above

Book: {title}
Author(s): {authors}

Text:
{text}"""


@dataclass
class ExtractedEntities:
    gutenberg_id: int
    characters:   list[dict] = field(default_factory=list)
    locations:    list[dict] = field(default_factory=list)
    objects:      list[dict] = field(default_factory=list)
    events:       list[dict] = field(default_factory=list)
    symbols:      list[dict] = field(default_factory=list)
    genre:        list[str]  = field(default_factory=list)
    atmosphere:   list[str]  = field(default_factory=list)
    concepts:     list[str]  = field(default_factory=list)
    time_periods: list[str]  = field(default_factory=list)
    themes:       list[str]  = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    interactions:  list[dict] = field(default_factory=list)
    causes:        list[dict] = field(default_factory=list)


def extract_entities(
    text_sample: str,
    record: BookRecord,
    client: httpx.Client,
    ollama_url: str,
    model: str = "mistral",
) -> ExtractedEntities:
    """
    Extract named entities from a section of a book via a local Ollama LLM.

    Uses Ollama's format="json" mode to guarantee parseable output. On any failure
    (HTTP error, malformed JSON, timeout) returns an empty ExtractedEntities rather
    than raising — one bad section must never abort a multi-day run.

    Args:
        text_sample: one sequential section of cleaned text (from chunker.split_into_sections)
        record: BookRecord for title/author context in the prompt
        client: shared httpx.Client
        ollama_url: Ollama server root, e.g. "http://localhost:11434"
        model: Ollama model name (e.g. "mistral", "phi3.5", "llama3.2")
    """
    prompt = _PROMPT.format(
        title=record.title,
        authors=", ".join(record.authors) or "Unknown",
        text=text_sample,
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",          # Ollama JSON mode — mandatory; see LEARNING_LOG gotcha #5
        "options": {"temperature": 0.1},
    }

    try:
        response = client.post(f"{ollama_url}/api/generate", json=payload, timeout=180.0)
        response.raise_for_status()
        data = json.loads(response.json().get("response", "{}"))

        return ExtractedEntities(
            gutenberg_id=record.gutenberg_id,
            characters=data.get("characters", []),
            locations=data.get("locations", []),
            objects=data.get("objects", []),
            events=data.get("events", []),
            symbols=data.get("symbols", []),
            genre=_as_list(data.get("genre", [])),
            atmosphere=_as_list(data.get("atmosphere", [])),
            concepts=_as_list(data.get("concepts", [])),
            time_periods=_as_list(data.get("time_periods", [])),
            themes=_as_list(data.get("themes", [])),
            relationships=data.get("relationships", []),
            interactions=data.get("interactions", []),
            causes=data.get("causes", []),
        )
    except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:
        logger.warning(
            "Extraction failed for book %d (%s): %s",
            record.gutenberg_id, record.title[:40], exc,
        )
        return ExtractedEntities(gutenberg_id=record.gutenberg_id)
