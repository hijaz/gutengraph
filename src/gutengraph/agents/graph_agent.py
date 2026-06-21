from __future__ import annotations

import logging
from pathlib import Path

import kuzu
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from gutengraph.agents.llm import get_llm
from gutengraph.agents.state import GutenState
from gutengraph.config import get_settings

logger = logging.getLogger(__name__)

_SCHEMA = """\
Node tables:
  Book(gutenberg_id INT, title STRING, download_count INT)
  Author(name STRING, birth_year INT, death_year INT)
  Subject(label STRING)
  Character(id STRING, name STRING, role STRING, character_type STRING,
            description STRING, motivation STRING, social_class STRING,
            arc_type STRING, gutenberg_id INT)
  Location(id STRING, name STRING, location_type STRING, climate STRING, gutenberg_id INT)
  Object(id STRING, name STRING, object_type STRING, description STRING, gutenberg_id INT)
  Event(id STRING, name STRING, event_type STRING, description STRING, gutenberg_id INT)
  Symbol(id STRING, name STRING, symbol_type STRING, represents STRING, gutenberg_id INT)
  Theme(label STRING)
  Concept(name STRING)
  TimePeriod(label STRING)
  Atmosphere(name STRING)
  Genre(name STRING)

Relationship tables:
  WROTE            Author → Book
  HAS_SUBJECT      Book → Subject
  HAS_THEME        Book → Theme
  BELONGS_TO       Book → Genre
  SET_IN           Book → TimePeriod
  EXPLORES         Book → Concept
  HAS_ATMOSPHERE   Book → Atmosphere,  Location → Atmosphere
  APPEARS_IN       Character → Book
  LOCATED_IN       Book → Location
  RELATED_TO       Character → Character          (relationship_type STRING)
  MOTIVATED_BY     Character → Concept
  SYMBOLIZES       Symbol → Concept
  INTERACTS_WITH   Character|Location|Object|Event|Symbol → same  (interaction_type STRING)
  CAUSES           Event → Event                  (description STRING)"""

_SYSTEM = f"""\
You are a Cypher query generator for KùzuDB v0.11 (embedded graph database).

CRITICAL RULES — follow these exactly:
1. NEVER match book title with = sign. Book titles have subtitles.
   WRONG: MATCH (b:Book {{title: 'Moby Dick'}})
   RIGHT: MATCH (b:Book) WHERE b.title CONTAINS 'Moby'
2. Edge directions matter. The schema below shows FROM type → TO type:
   - (Book)-[:LOCATED_IN]->(Location) — Book points TO Location
   - (Book)-[:HAS_ATMOSPHERE]->(Atmosphere) — Book points TO Atmosphere
   - (Book)-[:HAS_THEME]->(Theme) — Book points TO Theme
   - (Book)-[:BELONGS_TO]->(Genre) — Book points TO Genre
   - (Book)-[:EXPLORES]->(Concept) — Book points TO Concept
   - (Book)-[:SET_IN]->(TimePeriod) — Book points TO TimePeriod
   - (Character)-[:APPEARS_IN]->(Book) — Character points TO Book
   - (Author)-[:WROTE]->(Book) — Author points TO Book
3. KùzuDB Cypher is a SUBSET of Neo4j. These features DO NOT EXIST:
   NO FROM    NO OPTIONAL MATCH    NO CALL    NO UNWIND    NO EXISTS
   Use only: MATCH, WHERE, RETURN, WITH, ORDER BY, LIMIT, COLLECT, COUNT
4. Return ONLY the Cypher query — no explanation, no markdown fences.
5. LIMIT results to 20 unless the question asks for counting.
6. Always define variables before using them. MATCH before RETURN.
7. If the question cannot be answered, return: MATCH (b:Book) RETURN b.title LIMIT 5

Schema:
{_SCHEMA}"""


def graph_agent(state: GutenState) -> dict:
    settings = get_settings()
    db_path = settings.kuzu_db_path

    if not Path(db_path).exists():
        logger.warning("KùzuDB not found at %s", db_path)
        return {"graph_results": [], "cypher": ""}

    # ── Generate Cypher ───────────────────────────────────────────────────────
    llm = get_llm(temperature=0)
    cypher_msg = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=state["query"]),
    ])
    cypher = cypher_msg.content.strip().strip("`")
    # Strip any accidental ```cypher fences
    if cypher.lower().startswith("cypher"):
        cypher = cypher[6:].strip()

    logger.info("Generated Cypher:\n%s", cypher)

    # ── Execute ───────────────────────────────────────────────────────────────
    try:
        conn = kuzu.Connection(kuzu.Database(db_path))
        result = conn.execute(cypher)

        rows: list[dict] = []
        col_names = result.get_column_names()
        while result.has_next():
            row = result.get_next()
            rows.append(dict(zip(col_names, row)))

        # Build a visible summary with sample rows for the trace
        summary_parts = [f"KùzuDB returned {len(rows)} rows."]
        if rows:
            for i, row in enumerate(rows[:3]):
                # Truncate each value for readability
                display = {k: (v if not isinstance(v, list) else f"[{len(v)} items]")
                           for k, v in row.items()}
                summary_parts.append(f"  Row {i+1}: {display}")
            if len(rows) > 3:
                summary_parts.append(f"  ... and {len(rows) - 3} more rows")

        return {
            "graph_results": rows,
            "cypher":        cypher,
            "messages":      [cypher_msg, AIMessage(content="\n".join(summary_parts))],
        }
    except Exception as exc:
        logger.warning("Cypher execution failed (%s): %s", cypher[:80], exc)
        return {
            "graph_results": [],
            "cypher":        cypher,
            "messages":      [cypher_msg, AIMessage(content=f"Cypher execution failed: {exc}")],
        }
