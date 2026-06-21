#!/usr/bin/env python
"""
Quick KùzuDB inspection — entity counts, relationship counts, and sample rows.

Usage:
    python scripts/graph_stats.py              # counts only
    python scripts/graph_stats.py --samples    # counts + 3 sample rows per type
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import kuzu
from gutengraph.config import get_settings


NODE_TABLES = [
    "Book", "Author", "Subject",
    "Character", "Location", "Object", "Event", "Symbol",
    "Theme", "Concept", "TimePeriod", "Atmosphere", "Genre",
]

REL_TABLES = [
    "WROTE", "HAS_SUBJECT", "HAS_THEME", "SET_IN", "EXPLORES",
    "BELONGS_TO", "HAS_ATMOSPHERE", "APPEARS_IN", "LOCATED_IN",
    "RELATED_TO", "MOTIVATED_BY", "SYMBOLIZES", "CAUSES", "INTERACTS_WITH",
]

SAMPLE_QUERIES = {
    "Book":        "MATCH (n:Book) RETURN n.gutenberg_id, n.title LIMIT 3",
    "Author":      "MATCH (n:Author) RETURN n.name, n.birth_year LIMIT 3",
    "Character":   "MATCH (n:Character) RETURN n.name, n.role, n.character_type, n.motivation LIMIT 3",
    "Location":    "MATCH (n:Location) RETURN n.name, n.location_type, n.climate LIMIT 3",
    "Object":      "MATCH (n:Object) RETURN n.name, n.object_type LIMIT 3",
    "Event":       "MATCH (n:Event) RETURN n.name, n.event_type LIMIT 3",
    "Symbol":      "MATCH (n:Symbol) RETURN n.name, n.represents LIMIT 3",
    "Theme":       "MATCH (n:Theme) RETURN n.label LIMIT 3",
    "Concept":     "MATCH (n:Concept) RETURN n.name LIMIT 3",
    "Atmosphere":  "MATCH (n:Atmosphere) RETURN n.name LIMIT 3",
    "Genre":       "MATCH (n:Genre) RETURN n.name LIMIT 3",
    "TimePeriod":  "MATCH (n:TimePeriod) RETURN n.label LIMIT 3",
    "APPEARS_IN":  "MATCH (ch:Character)-[:APPEARS_IN]->(b:Book) RETURN ch.name, b.title LIMIT 3",
    "RELATED_TO":  "MATCH (a:Character)-[r:RELATED_TO]->(b:Character) RETURN a.name, r.relationship_type, b.name LIMIT 3",
    "INTERACTS_WITH": "MATCH (a)-[r:INTERACTS_WITH]->(b) RETURN labels(a)[0], a.name, r.interaction_type, labels(b)[0], b.name LIMIT 3",
    "CAUSES":      "MATCH (e1:Event)-[r:CAUSES]->(e2:Event) RETURN e1.name, r.description, e2.name LIMIT 3",
    "HAS_ATMOSPHERE": "MATCH (n)-[:HAS_ATMOSPHERE]->(a:Atmosphere) RETURN n.title, a.name LIMIT 3",
}


def fmt_row(row: list) -> str:
    return "  " + " | ".join(str(v)[:40] if v is not None else "—" for v in row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="Print sample rows for each type")
    parser.add_argument("--db", help="Override KùzuDB path")
    args = parser.parse_args()

    db_path = args.db or get_settings().kuzu_db_path
    if not Path(db_path).exists():
        print(f"KùzuDB not found at {db_path}")
        print("Run `python scripts/ingest.py --pass 2` first.")
        sys.exit(1)

    conn = kuzu.Connection(kuzu.Database(db_path))

    # ── Node counts ───────────────────────────────────────────────────────────
    print("\nNODES")
    print(f"  {'Type':<16} {'Count':>8}")
    print(f"  {'-'*16} {'-'*8}")
    node_totals = {}
    for table in NODE_TABLES:
        try:
            n = conn.execute(f"MATCH (n:{table}) RETURN COUNT(n)").get_next()[0]
        except Exception:
            n = 0
        node_totals[table] = n
        print(f"  {table:<16} {n:>8,}")

    # ── Relationship counts ───────────────────────────────────────────────────
    print("\nRELATIONSHIPS")
    print(f"  {'Type':<18} {'Count':>8}")
    print(f"  {'-'*18} {'-'*8}")
    rel_totals = {}
    for table in REL_TABLES:
        try:
            n = conn.execute(f"MATCH ()-[r:{table}]->() RETURN COUNT(r)").get_next()[0]
        except Exception:
            n = 0
        rel_totals[table] = n
        print(f"  {table:<18} {n:>8,}")

    total_nodes = sum(node_totals.values())
    total_rels  = sum(rel_totals.values())
    print(f"\n  Total nodes: {total_nodes:,}   Total relationships: {total_rels:,}")

    # ── Samples ───────────────────────────────────────────────────────────────
    if args.samples:
        print("\nSAMPLES")
        for table, query in SAMPLE_QUERIES.items():
            count = node_totals.get(table) or rel_totals.get(table, 0)
            if count == 0:
                continue
            print(f"\n  {table}")
            try:
                res = conn.execute(query)
                while res.has_next():
                    print(fmt_row(res.get_next()))
            except Exception as e:
                print(f"  (query failed: {e})")


if __name__ == "__main__":
    main()
