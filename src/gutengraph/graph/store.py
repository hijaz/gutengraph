from __future__ import annotations

import logging
from pathlib import Path

import kuzu

from gutengraph.config import get_settings
from gutengraph.graph.schema import init_schema
from gutengraph.ingestion.catalog import BookRecord
from gutengraph.ingestion.extractor import ExtractedEntities

logger = logging.getLogger(__name__)

# Module-level lazy singleton — one DB + connection per process.
# The ingestion pipeline is single-threaded; no locking needed.
_db: kuzu.Database | None = None
_conn: kuzu.Connection | None = None

# Whitelist of node table names accepted in f-string Cypher queries.
# Values come from the LLM-extracted from_type/to_type fields — this
# whitelist prevents any injection if the LLM produces unexpected values.
_VALID_ENTITY_TYPES = {"Character", "Location", "Object", "Event", "Symbol"}


def get_connection() -> kuzu.Connection:
    global _db, _conn
    if _conn is None:
        db_path = Path(get_settings().kuzu_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)  # create parent only — kuzu owns db_path itself
        _db = kuzu.Database(str(db_path))
        _conn = kuzu.Connection(_db)
        init_schema(_conn)
        logger.info("KùzuDB opened at %s", db_path)
    return _conn


def upsert_book_record(record: BookRecord, conn: kuzu.Connection | None = None) -> None:
    """Write bibliographic data from a BookRecord into KùzuDB. Idempotent via MERGE."""
    c = conn or get_connection()

    c.execute(
        "MERGE (b:Book {gutenberg_id: $id}) "
        "SET b.title = $title, b.download_count = $dl",
        parameters={"id": record.gutenberg_id, "title": record.title, "dl": record.download_count},
    )

    for i, name in enumerate(record.authors):
        birth = record.birth_years[i] if i < len(record.birth_years) else 0
        death = record.death_years[i] if i < len(record.death_years) else 0
        c.execute(
            "MERGE (a:Author {name: $name}) SET a.birth_year = $birth, a.death_year = $death",
            parameters={"name": name, "birth": birth, "death": death},
        )
        c.execute(
            "MATCH (a:Author {name: $name}), (b:Book {gutenberg_id: $id}) MERGE (a)-[:WROTE]->(b)",
            parameters={"name": name, "id": record.gutenberg_id},
        )

    for subject in record.subjects:
        c.execute("MERGE (s:Subject {label: $label})", parameters={"label": subject})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $id}), (s:Subject {label: $label}) MERGE (b)-[:HAS_SUBJECT]->(s)",
            parameters={"id": record.gutenberg_id, "label": subject},
        )


def upsert_extracted_entities(
    entities: ExtractedEntities,
    record: BookRecord,
    conn: kuzu.Connection | None = None,
) -> None:
    """
    Write all LLM-extracted entities and relationships into KùzuDB.

    Called once per book section — the same book is processed in multiple
    sections and this function is called after each. KùzuDB MERGE handles
    deduplication: "Captain Ahab" in section 3 and section 18 resolves to
    the same Character node. The Book node must already exist (the
    bibliographic pre-pass runs before extraction).
    """
    c = conn or get_connection()
    book_id = entities.gutenberg_id

    # ── Characters ────────────────────────────────────────────────────────────
    for char in entities.characters:
        name = char.get("name", "").strip()
        if not name:
            continue
        cid = f"{name}_{book_id}"
        # $desc is a reserved word in KùzuDB (parsed as DESC from ORDER BY).
        # All description parameters use $description to avoid the parser error.
        c.execute(
            "MERGE (ch:Character {id: $id}) "
            "SET ch.name = $name, ch.role = $role, ch.character_type = $ctype, "
            "ch.description = $description, ch.motivation = $motiv, "
            "ch.social_class = $cls, ch.arc_type = $arc, ch.gutenberg_id = $book_id",
            parameters={
                "id": cid, "name": name,
                "role":        char.get("role", "supporting"),
                "ctype":       char.get("character_type", "human"),
                "description": char.get("description", ""),
                "motiv":       char.get("motivation", "unknown"),
                "cls":         char.get("social_class", "other"),
                "arc":         char.get("arc_type", "unknown"),
                "book_id":     book_id,
            },
        )
        c.execute(
            "MATCH (ch:Character {id: $cid}), (b:Book {gutenberg_id: $book_id}) "
            "MERGE (ch)-[:APPEARS_IN]->(b)",
            parameters={"cid": cid, "book_id": book_id},
        )

    # ── Locations ─────────────────────────────────────────────────────────────
    for loc in entities.locations:
        name = loc.get("name", "").strip()
        if not name:
            continue
        lid = f"{name}_{book_id}"
        c.execute(
            "MERGE (l:Location {id: $id}) SET "
            "l.name = $name, l.location_type = $type, l.climate = $climate, l.gutenberg_id = $book_id",
            parameters={
                "id": lid, "name": name,
                "type":    loc.get("type", "other"),
                "climate": loc.get("climate", "other"),
                "book_id": book_id,
            },
        )
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (l:Location {id: $lid}) "
            "MERGE (b)-[:LOCATED_IN]->(l)",
            parameters={"book_id": book_id, "lid": lid},
        )

    # ── Objects ───────────────────────────────────────────────────────────────
    for obj in entities.objects:
        name = obj.get("name", "").strip()
        if not name:
            continue
        oid = f"{name}_{book_id}"
        c.execute(
            "MERGE (o:Object {id: $id}) SET "
            "o.name = $name, o.object_type = $type, o.description = $description, o.gutenberg_id = $book_id",
            parameters={
                "id": oid, "name": name,
                "type": obj.get("type", "other"),
                "description": obj.get("description", ""),
                "book_id": book_id,
            },
        )

    # ── Events ────────────────────────────────────────────────────────────────
    for evt in entities.events:
        name = evt.get("name", "").strip()
        if not name:
            continue
        eid = f"{name}_{book_id}"
        c.execute(
            "MERGE (e:Event {id: $id}) SET "
            "e.name = $name, e.event_type = $type, e.description = $description, e.gutenberg_id = $book_id",
            parameters={
                "id": eid, "name": name,
                "type": evt.get("type", "other"),
                "description": evt.get("description", ""),
                "book_id": book_id,
            },
        )

    # ── Symbols ───────────────────────────────────────────────────────────────
    for sym in entities.symbols:
        name = sym.get("name", "").strip()
        if not name:
            continue
        sid = f"{name}_{book_id}"
        c.execute(
            "MERGE (s:Symbol {id: $id}) SET "
            "s.name = $name, s.symbol_type = $type, s.represents = $rep, s.gutenberg_id = $book_id",
            parameters={
                "id": sid, "name": name,
                "type": sym.get("symbol_type", "other"),
                "rep":  sym.get("represents", ""),
                "book_id": book_id,
            },
        )

    # ── Shared concept nodes + book-level edges ────────────────────────────────
    for concept_name in entities.concepts:
        label = concept_name.strip().lower()
        if not label:
            continue
        c.execute("MERGE (con:Concept {name: $name})", parameters={"name": label})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (con:Concept {name: $name}) "
            "MERGE (b)-[:EXPLORES]->(con)",
            parameters={"book_id": book_id, "name": label},
        )

    # ── Time periods ──────────────────────────────────────────────────────────
    for period in entities.time_periods:
        label = period.strip()
        if not label:
            continue
        c.execute("MERGE (tp:TimePeriod {label: $label})", parameters={"label": label})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (tp:TimePeriod {label: $label}) "
            "MERGE (b)-[:SET_IN]->(tp)",
            parameters={"book_id": book_id, "label": label},
        )

    # ── Themes ────────────────────────────────────────────────────────────────
    for theme in entities.themes:
        label = theme.strip()
        if not label:
            continue
        c.execute("MERGE (t:Theme {label: $label})", parameters={"label": label})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (t:Theme {label: $label}) "
            "MERGE (b)-[:HAS_THEME]->(t)",
            parameters={"book_id": book_id, "label": label},
        )

    # ── Genre ─────────────────────────────────────────────────────────────────
    for genre_name in entities.genre:
        label = genre_name.strip()
        if not label:
            continue
        c.execute("MERGE (g:Genre {name: $name})", parameters={"name": label})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (g:Genre {name: $name}) "
            "MERGE (b)-[:BELONGS_TO]->(g)",
            parameters={"book_id": book_id, "name": label},
        )

    # ── Atmosphere (book-level) ────────────────────────────────────────────────
    for atm in entities.atmosphere:
        label = atm.strip().lower()
        if not label:
            continue
        c.execute("MERGE (a:Atmosphere {name: $name})", parameters={"name": label})
        c.execute(
            "MATCH (b:Book {gutenberg_id: $book_id}), (a:Atmosphere {name: $name}) "
            "MERGE (b)-[:HAS_ATMOSPHERE]->(a)",
            parameters={"book_id": book_id, "name": label},
        )
        # Also link atmosphere to any locations extracted in this section
        for loc in entities.locations:
            loc_name = loc.get("name", "").strip()
            if not loc_name:
                continue
            lid = f"{loc_name}_{book_id}"
            try:
                c.execute(
                    "MATCH (l:Location {id: $lid}), (a:Atmosphere {name: $name}) "
                    "MERGE (l)-[:HAS_ATMOSPHERE]->(a)",
                    parameters={"lid": lid, "name": label},
                )
            except Exception:
                pass

    # ── Character → Concept via motivation ────────────────────────────────────
    for char in entities.characters:
        name = char.get("name", "").strip()
        motiv = char.get("motivation", "unknown").strip().lower()
        if not name or motiv in ("unknown", "other", ""):
            continue
        cid = f"{name}_{book_id}"
        c.execute("MERGE (con:Concept {name: $name})", parameters={"name": motiv})
        try:
            c.execute(
                "MATCH (ch:Character {id: $cid}), (con:Concept {name: $name}) "
                "MERGE (ch)-[:MOTIVATED_BY]->(con)",
                parameters={"cid": cid, "name": motiv},
            )
        except Exception as exc:
            logger.debug("Skipped MOTIVATED_BY for %s: %s", name, exc)

    # ── Symbol → Concept via represents ──────────────────────────────────────
    for sym in entities.symbols:
        sym_name = sym.get("name", "").strip()
        represents = sym.get("represents", "").strip().lower()
        if not sym_name or not represents:
            continue
        sid = f"{sym_name}_{book_id}"
        c.execute("MERGE (con:Concept {name: $name})", parameters={"name": represents})
        try:
            c.execute(
                "MATCH (s:Symbol {id: $sid}), (con:Concept {name: $name}) "
                "MERGE (s)-[:SYMBOLIZES]->(con)",
                parameters={"sid": sid, "name": represents},
            )
        except Exception as exc:
            logger.debug("Skipped SYMBOLIZES for %s: %s", sym_name, exc)

    # ── Character ↔ Character relationships (RELATED_TO) ──────────────────────
    for rel in entities.relationships:
        from_name = rel.get("from", "").strip()
        to_name   = rel.get("to", "").strip()
        rel_type  = rel.get("type", "").strip()
        if not from_name or not to_name:
            continue
        try:
            c.execute(
                "MATCH (a:Character {id: $fid}), (b:Character {id: $tid}) "
                "MERGE (a)-[r:RELATED_TO]->(b) SET r.relationship_type = $type",
                parameters={
                    "fid": f"{from_name}_{book_id}",
                    "tid": f"{to_name}_{book_id}",
                    "type": rel_type,
                },
            )
        except Exception as exc:
            logger.debug("Skipped RELATED_TO %s→%s: %s", from_name, to_name, exc)

    # ── Cross-entity interactions (INTERACTS_WITH) ────────────────────────────
    for iact in entities.interactions:
        from_name = iact.get("from_entity", "").strip()
        to_name   = iact.get("to_entity", "").strip()
        from_type = iact.get("from_type", "").strip()
        to_type   = iact.get("to_type", "").strip()
        itype     = iact.get("type", "").strip()
        if not all([from_name, to_name, from_type, to_type]):
            continue
        if from_type not in _VALID_ENTITY_TYPES or to_type not in _VALID_ENTITY_TYPES:
            continue
        if from_type == "Character" and to_type == "Character":
            continue  # character-character goes through RELATED_TO
        try:
            c.execute(
                f"MATCH (a:{from_type} {{id: $fid}}), (b:{to_type} {{id: $tid}}) "
                "MERGE (a)-[r:INTERACTS_WITH]->(b) "
                "SET r.interaction_type = $itype",
                parameters={
                    "fid":   f"{from_name}_{book_id}",
                    "tid":   f"{to_name}_{book_id}",
                    "itype": itype,
                },
            )
        except Exception as exc:
            logger.debug(
                "Skipped INTERACTS_WITH %s(%s)→%s(%s): %s",
                from_name, from_type, to_name, to_type, exc,
            )

    # ── Event → Event causality (CAUSES) ─────────────────────────────────────
    for cause in entities.causes:
        from_evt = cause.get("from_event", "").strip()
        to_evt   = cause.get("to_event", "").strip()
        desc     = cause.get("description", "").strip()
        if not from_evt or not to_evt:
            continue
        try:
            c.execute(
                "MATCH (e1:Event {id: $fid}), (e2:Event {id: $tid}) "
                "MERGE (e1)-[r:CAUSES]->(e2) SET r.description = $description",
                parameters={
                    "fid":  f"{from_evt}_{book_id}",
                    "tid":  f"{to_evt}_{book_id}",
                    "description": desc,
                },
            )
        except Exception as exc:
            logger.debug("Skipped CAUSES %s→%s: %s", from_evt, to_evt, exc)
