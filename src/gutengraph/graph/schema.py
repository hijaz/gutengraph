from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import kuzu

# Node tables must be created before relationship tables — KùzuDB validates
# that both endpoint node types exist when a REL TABLE is created.
_NODE_DDL = [
    # ── Bibliographic layer (from catalog.rdf) ───────────────────────────────
    """CREATE NODE TABLE IF NOT EXISTS Book(
        gutenberg_id   INT64,
        title          STRING,
        download_count INT64,
        PRIMARY KEY(gutenberg_id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Author(
        name       STRING,
        birth_year INT64,
        death_year INT64,
        PRIMARY KEY(name)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Subject(
        label STRING,
        PRIMARY KEY(label)
    )""",

    # ── Shared concept nodes (one node per unique value, cross-book) ──────────
    # These are NOT scoped to a single book — "revenge" as a Concept is shared
    # by every book that references it, enabling cross-book graph traversal.
    """CREATE NODE TABLE IF NOT EXISTS Theme(
        label STRING,
        PRIMARY KEY(label)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Concept(
        name STRING,
        PRIMARY KEY(name)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS TimePeriod(
        label STRING,
        PRIMARY KEY(label)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Atmosphere(
        name STRING,
        PRIMARY KEY(name)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Genre(
        name STRING,
        PRIMARY KEY(name)
    )""",

    # ── Book-scoped literary entities (id = "{name}_{gutenberg_id}") ─────────
    # The same name in two different books creates two separate nodes.
    # character_type distinguishes human characters from ghosts, monsters, etc.
    """CREATE NODE TABLE IF NOT EXISTS Character(
        id             STRING,
        name           STRING,
        role           STRING,
        character_type STRING,
        description    STRING,
        motivation     STRING,
        social_class   STRING,
        arc_type       STRING,
        gutenberg_id   INT64,
        PRIMARY KEY(id)
    )""",
    # climate captures the objective physical environment (arctic, tropical…)
    # as distinct from the subjective Atmosphere node (isolation, dread…)
    """CREATE NODE TABLE IF NOT EXISTS Location(
        id            STRING,
        name          STRING,
        location_type STRING,
        climate       STRING,
        gutenberg_id  INT64,
        PRIMARY KEY(id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Object(
        id           STRING,
        name         STRING,
        object_type  STRING,
        description  STRING,
        gutenberg_id INT64,
        PRIMARY KEY(id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Event(
        id           STRING,
        name         STRING,
        event_type   STRING,
        description  STRING,
        gutenberg_id INT64,
        PRIMARY KEY(id)
    )""",
    """CREATE NODE TABLE IF NOT EXISTS Symbol(
        id           STRING,
        name         STRING,
        symbol_type  STRING,
        represents   STRING,
        gutenberg_id INT64,
        PRIMARY KEY(id)
    )""",
]

_REL_DDL = [
    # ── Bibliographic ─────────────────────────────────────────────────────────
    "CREATE REL TABLE IF NOT EXISTS WROTE(FROM Author TO Book)",
    "CREATE REL TABLE IF NOT EXISTS HAS_SUBJECT(FROM Book TO Subject)",
    "CREATE REL TABLE IF NOT EXISTS HAS_THEME(FROM Book TO Theme)",
    "CREATE REL TABLE IF NOT EXISTS SET_IN(FROM Book TO TimePeriod)",
    "CREATE REL TABLE IF NOT EXISTS EXPLORES(FROM Book TO Concept)",
    "CREATE REL TABLE IF NOT EXISTS BELONGS_TO(FROM Book TO Genre)",

    # ── Atmosphere — applies to both Books and Locations ──────────────────────
    # A book can have an overall atmosphere; individual locations can too.
    # Multi-FROM/TO in one table avoids duplicate edge semantics.
    """CREATE REL TABLE IF NOT EXISTS HAS_ATMOSPHERE(
        FROM Book     TO Atmosphere,
        FROM Location TO Atmosphere
    )""",

    # ── Character placement ───────────────────────────────────────────────────
    "CREATE REL TABLE IF NOT EXISTS APPEARS_IN(FROM Character TO Book)",
    "CREATE REL TABLE IF NOT EXISTS LOCATED_IN(FROM Book TO Location)",

    # ── Character dynamics ────────────────────────────────────────────────────
    "CREATE REL TABLE IF NOT EXISTS RELATED_TO(FROM Character TO Character, relationship_type STRING)",
    "CREATE REL TABLE IF NOT EXISTS MOTIVATED_BY(FROM Character TO Concept)",

    # ── Symbolic layer ────────────────────────────────────────────────────────
    "CREATE REL TABLE IF NOT EXISTS SYMBOLIZES(FROM Symbol TO Concept)",

    # ── Event causality ───────────────────────────────────────────────────────
    # Supports variable-length path queries: MATCH (e1)-[:CAUSES*1..4]->(e2)
    "CREATE REL TABLE IF NOT EXISTS CAUSES(FROM Event TO Event, description STRING)",

    # ── Cross-entity generic interactions ─────────────────────────────────────
    # Covers all entity-pair combinations not handled by typed tables above.
    # interaction_type holds the LLM-extracted verb (uses, witnesses, causes, etc.)
    """CREATE REL TABLE IF NOT EXISTS INTERACTS_WITH(
        FROM Character TO Object,
        FROM Character TO Event,
        FROM Character TO Location,
        FROM Character TO Symbol,
        FROM Object    TO Character,
        FROM Object    TO Location,
        FROM Object    TO Event,
        FROM Event     TO Character,
        FROM Event     TO Location,
        FROM Symbol    TO Character,
        FROM Symbol    TO Location,
        interaction_type STRING,
        description      STRING
    )""",
]


def init_schema(conn: "kuzu.Connection") -> None:
    """
    Create all node and relationship tables if they don't already exist.

    Safe to call on every startup — IF NOT EXISTS means this is idempotent.
    Nodes must be created before relationships (KùzuDB enforces this at DDL time).
    """
    for stmt in _NODE_DDL + _REL_DDL:
        conn.execute(stmt)
