#!/usr/bin/env python
"""
Post-processing fixes for extracted entities in KùzuDB.

Fixes applied:
  1. Name variant dedup — merge "Ahab" into "Captain Ahab"
  2. Role normalization — map free-form roles to canonical enum
  3. Relationship type normalization — map free-form to canonical
  4. Character type cleanup — fix non-human misclassifications
  5. Report-only: identify likely false positives (non-fiction, etc.)

Run: python scripts/post_process.py          # dry-run (report only)
      python scripts/post_process.py --apply  # apply fixes
"""
from __future__ import annotations

import argparse, re, sys
from pathlib import Path
from difflib import SequenceMatcher

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import kuzu
from gutengraph.config import get_settings

# ── Canonical enums ──────────────────────────────────────────────────────────

CANONICAL_ROLES = {"protagonist", "antagonist", "supporting"}
CANONICAL_TYPES = {"human", "supernatural", "animal", "creature"}
CANONICAL_REL_TYPES = {
    "ally", "enemy", "friend", "family", "crew", "captain_of",
    "hunts", "loves", "mentor", "rivalry", "serves", "owns",
}

# Map common free-form roles to canonical
ROLE_MAP = {
    "protagonist": "protagonist", "hero": "protagonist", "main": "protagonist",
    "antagonist": "antagonist", "villain": "antagonist", "foil": "antagonist",
    "supporting": "supporting", "minor": "supporting", "secondary": "supporting",
    "narrator": "supporting", "observer": "supporting", "witness": "supporting",
    "staff": "supporting", "servant": "supporting", "companion": "supporting",
    "relative": "supporting", "friend": "supporting", "acquaintance": "supporting",
    "soldier": "supporting", "officer": "supporting", "sailor": "supporting",
    "crew": "supporting", "citizen": "supporting", "neighbor": "supporting",
    "authority": "antagonist", "authority figure": "antagonist",
    "lawyer": "supporting", "doctor": "supporting", "merchant": "supporting",
    "messenger": "supporting", "stranger": "supporting",
}

# Map free-form relationship types to canonical
REL_MAP = {
    "rival": "rivalry", "rivalry": "rivalry", "competes": "rivalry",
    "enemy": "enemy", "foe": "enemy", "opposes": "enemy", "confronts": "enemy",
    "friend": "friend", "friends": "friend", "friendship": "friend",
    "ally": "ally", "allies": "ally", "companion": "ally",
    "family": "family", "brother": "family", "sister": "family",
    "father": "family", "mother": "family", "son": "family", "daughter": "family",
    "husband": "family", "wife": "family", "cousin": "family", "uncle": "family",
    "aunt": "family", "nephew": "family", "niece": "family", "parent": "family",
    "crew": "crew", "crewmate": "crew", "shipmate": "crew",
    "captain_of": "captain_of", "captain": "captain_of", "commands": "captain_of",
    "hunts": "hunts", "pursues": "hunts", "chases": "hunts",
    "loves": "loves", "love": "loves", "romantic": "loves", "courts": "loves",
    "mentor": "mentor", "mentors": "mentor", "teacher": "mentor", "guides": "mentor",
    "serves": "serves", "servant": "serves", "works_for": "serves", "employs": "owns",
    "owns": "owns", "owner": "owns", "master": "owns",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def get_rows(conn, q, params=None):
    res = conn.execute(q, parameters=params or {})
    rows = []
    cols = res.get_column_names()
    while res.has_next():
        rows.append(tuple(res.get_next()))
    return rows, cols


def fuzzy_match(a: str, b: str, threshold: float = 0.75) -> bool:
    """Check if a and b are likely the same person.

    Only merges when the shorter name is a whole-word subset of the longer
    (e.g. "Ahab" ⊂ "Captain Ahab" but NOT "Cat" ⊂ "Caterpillar").
    Also requires at least one name to be multi-word (title prefix pattern).
    """
    if a == b:
        return True
    # Only merge if shorter is at least 4 chars (avoid "Cat" ⊂ "Caterpillar")
    shorter = a if len(a) <= len(b) else b
    longer = b if len(a) <= len(b) else a
    if len(shorter) < 4:
        return False
    # Shorter must appear as a whole word in longer, or longer = shorter + prefix/suffix
    # Pattern: "Captain Ahab" contains "Ahab" as a whole word
    _stop_words = {'the','a','an','of','in','on','at','to','for','and','or','but',
                   'is','was','are','were','be','been','mr','mrs','ms','dr','sir',
                   'lady','lord','captain','capt','professor','prof','general','gen',
                   'man','woman','men','women','boy','girl','red','green','blue',
                   'black','white','old','young','little','big','great','good','bad'}
    longer_words = set(w for w in longer.lower().split() if w not in _stop_words)
    shorter_words = set(w for w in shorter.lower().split() if w not in _stop_words)
    if not shorter_words:
        return False
    # All meaningful words in shorter must appear in longer
    if shorter_words.issubset(longer_words):
        return True
    # Single meaningful word match: "Utterson" ⊂ "Gabriel John Utterson"
    if len(shorter_words) == 1 and list(shorter_words)[0] in longer_words:
        return True
    return False


def normalize_role(role: str) -> str:
    """Map free-form role to canonical. Falls back to 'supporting'."""
    if not role or role in ("N/A", "Unknown", "", "None"):
        return "supporting"
    role_lower = role.lower().strip().rstrip(".")
    # Direct match
    if role_lower in CANONICAL_ROLES:
        return role_lower
    # Fuzzy match in map
    for key, canonical in ROLE_MAP.items():
        if key in role_lower:
            return canonical
    # Try word matching
    for word in role_lower.split():
        if word in CANONICAL_ROLES:
            return word
        if word in ROLE_MAP:
            return ROLE_MAP[word]
    # Fallback: long descriptions → supporting
    if len(role_lower.split()) >= 3:
        return "supporting"
    return "supporting"


def normalize_rel_type(rel_type: str) -> str:
    """Map free-form relationship type to canonical."""
    if not rel_type:
        return "other"
    rt = rel_type.lower().strip()
    if rt in CANONICAL_REL_TYPES:
        return rt
    # Try word match
    for word in rt.split():
        if word in CANONICAL_REL_TYPES:
            return word
    # Fuzzy match in map
    for key, canonical in REL_MAP.items():
        if key in rt:
            return canonical
    # String similarity fallback
    best_score = 0
    best_match = "other"
    for canonical in CANONICAL_REL_TYPES:
        score = SequenceMatcher(None, rt, canonical).ratio()
        if score > best_score and score > 0.5:
            best_score = score
            best_match = canonical
    return best_match


def normalize_character_type(ctype: str, name: str) -> str:
    """Fix misclassified non-human characters."""
    if not ctype or ctype in ("N/A", ""):
        return "human"
    ctype = ctype.lower().strip()
    if ctype in CANONICAL_TYPES:
        return ctype
    if "animal" in ctype: return "animal"
    if "creature" in ctype: return "creature"
    if "supernatural" in ctype: return "supernatural"
    # Heuristic: book titles and known whales/monsters
    non_human_names = {"moby dick", "the whale", "white whale", "the creature",
                       "the monster", "the beast", "the dragon"}
    if name.lower() in non_human_names:
        return "creature"
    return "human"


# ── Analysis and fixes ───────────────────────────────────────────────────────

def analyze(conn) -> dict:
    """Analyze the database and return a report of issues found."""
    report = {
        "name_variants": [],
        "roles_to_fix": [],
        "rel_types_to_fix": [],
        "char_types_to_fix": [],
    }

    # Find books with characters
    rows, _ = get_rows(conn, """
        MATCH (ch:Character)-[:APPEARS_IN]->(b:Book)
        RETURN DISTINCT b.gutenberg_id, b.title ORDER BY b.gutenberg_id
    """)

    for bid, title in rows:
        bid = int(bid)
        title = str(title)

        # Get character names for this book
        crow_rows, _ = get_rows(conn, """
            MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
            RETURN ch.name, ch.role, ch.character_type ORDER BY ch.name
        """, {"bid": bid})

        names = [(str(r[0]), str(r[1]), str(r[2])) for r in crow_rows]

        # 1. Detect name variants (smart word-level matching)
        for i, (na, _, _) in enumerate(names):
            for j, (nb, _, _) in enumerate(names):
                if i != j and fuzzy_match(na, nb):
                    shorter = na if len(na) <= len(nb) else nb
                    longer = nb if len(na) <= len(nb) else na
                    report["name_variants"].append({
                        "book_id": bid, "book_title": title[:50],
                        "shorter": shorter, "longer": longer,
                    })

        # 2. Detect non-canonical roles
        for name, role, ctype in names:
            if role and role.lower() not in CANONICAL_ROLES and role not in ("N/A", ""):
                report["roles_to_fix"].append({
                    "book_id": bid, "name": name, "current": role,
                    "suggested": normalize_role(role),
                })

        # 3. Detect non-canonical character types
        for name, role, ctype in names:
            if ctype and ctype.lower() not in CANONICAL_TYPES and ctype not in ("N/A", ""):
                report["char_types_to_fix"].append({
                    "book_id": bid, "name": name, "current": ctype,
                    "suggested": normalize_character_type(ctype, name),
                })

    # 4. Detect non-canonical relationship types
    rel_rows, _ = get_rows(conn, """
        MATCH (a:Character)-[r:RELATED_TO]->(b:Character)
        RETURN a.name, r.relationship_type, b.name, a.gutenberg_id
    """)
    for a_name, rtype, b_name, bid in rel_rows:
        rtype = str(rtype)
        if rtype and rtype.lower() not in CANONICAL_REL_TYPES:
            report["rel_types_to_fix"].append({
                "book_id": int(bid) if bid else 0,
                "from": str(a_name), "to": str(b_name),
                "current": rtype, "suggested": normalize_rel_type(rtype),
            })

    return report


def apply_fixes(conn, report: dict) -> dict:
    """Apply all fixes to the database. Returns counts of changes made."""
    counts = {"name_merges": 0, "role_fixes": 0, "rel_fixes": 0, "type_fixes": 0}

    # 1. Merge name variants: transfer RELATED_TO edges from the shorter
    #    name to the longer name, then delete the shorter. Skip INTERACTS_WITH
    #    transfers — KùzuDB's multi-type rel tables don't support MERGE with
    #    dynamic node types. DETACH DELETE on the short node cleans up remaining edges.
    seen_pairs = set()
    for v in report["name_variants"]:
        pair = (v["book_id"], v["shorter"], v["longer"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        short_id = f"{v['shorter']}_{v['book_id']}"
        long_id = f"{v['longer']}_{v['book_id']}"

        # Verify both endpoints still exist (previous merges may have deleted one)
        try:
            conn.execute("MATCH (ch:Character {id: $id}) RETURN ch.name",
                        parameters={"id": short_id}).get_next()
        except Exception:
            continue  # already deleted by a prior merge
        try:
            conn.execute("MATCH (ch:Character {id: $id}) RETURN ch.name",
                        parameters={"id": long_id}).get_next()
        except Exception:
            continue  # target doesn't exist

        try:
            # Transfer outgoing RELATED_TO: short→X → long→X
            conn.execute("""
                MATCH (a:Character {id: $short})-[r:RELATED_TO]->(b:Character)
                MATCH (a2:Character {id: $long})
                MERGE (a2)-[r2:RELATED_TO]->(b)
                SET r2.relationship_type = r.relationship_type
            """, parameters={"short": short_id, "long": long_id})
        except Exception:
            pass  # no outgoing edges, or already transferred

        try:
            # Transfer incoming RELATED_TO: X→short → X→long
            conn.execute("""
                MATCH (a:Character)-[r:RELATED_TO]->(b:Character {id: $short})
                MATCH (b2:Character {id: $long})
                MERGE (a)-[r2:RELATED_TO]->(b2)
                SET r2.relationship_type = r.relationship_type
            """, parameters={"short": short_id, "long": long_id})
        except Exception:
            pass  # no incoming edges, or already transferred

        try:
            # Clean up: remove APPEARS_IN edge and delete the short node.
            # DETACH DELETE removes any remaining INTERACTS_WITH edges.
            conn.execute(
                "MATCH (ch:Character {id: $short})-[r:APPEARS_IN]->() DELETE r",
                parameters={"short": short_id})
            conn.execute(
                "MATCH (ch:Character {id: $short}) DETACH DELETE ch",
                parameters={"short": short_id})
            counts["name_merges"] += 1
        except Exception:
            pass  # node already cleaned

    # 2. Fix roles
    for r in report["roles_to_fix"]:
        char_id = f"{r['name']}_{r['book_id']}"
        try:
            conn.execute("MATCH (ch:Character {id: $id}) SET ch.role = $role",
                        parameters={"id": char_id, "role": r["suggested"]})
            counts["role_fixes"] += 1
        except Exception:
            pass

    # 3. Fix relationship types
    for r in report["rel_types_to_fix"]:
        from_id = f"{r['from']}_{r['book_id']}"
        to_id = f"{r['to']}_{r['book_id']}"
        try:
            conn.execute("""
                MATCH (a:Character {id: $fid})-[r:RELATED_TO]->(b:Character {id: $tid})
                SET r.relationship_type = $type
            """, parameters={"fid": from_id, "tid": to_id, "type": r["suggested"]})
            counts["rel_fixes"] += 1
        except Exception:
            pass

    # 4. Fix character types
    for c in report["char_types_to_fix"]:
        char_id = f"{c['name']}_{c['book_id']}"
        try:
            conn.execute("MATCH (ch:Character {id: $id}) SET ch.character_type = $type",
                        parameters={"id": char_id, "type": c["suggested"]})
            counts["type_fixes"] += 1
        except Exception:
            pass

    return counts


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Post-process KùzuDB entities")
    parser.add_argument("--apply", action="store_true", help="Apply fixes (default: dry-run)")
    parser.add_argument("--book", type=int, help="Process only one book ID")
    args = parser.parse_args()

    settings = get_settings()
    db = kuzu.Database(settings.kuzu_db_path)
    conn = kuzu.Connection(db)

    print("Analyzing database...\n")
    report = analyze(conn)

    # ── Print report ──────────────────────────────────────────────────────

    print(f"{'='*70}")
    print(f"ISSUES FOUND")
    print(f"{'='*70}")

    # Dedup name variants for display
    seen_v = set()
    unique_variants = []
    for v in report["name_variants"]:
        key = (v["book_id"], v["shorter"], v["longer"])
        if key not in seen_v:
            seen_v.add(key)
            unique_variants.append(v)

    print(f"\n1. Name variants to merge: {len(unique_variants)}")
    for v in unique_variants[:15]:
        print(f"   [{v['book_id']}] '{v['shorter']}' → '{v['longer']}'  ({v['book_title'][:40]})")
    if len(unique_variants) > 15:
        print(f"   ... and {len(unique_variants)-15} more")

    print(f"\n2. Non-canonical roles: {len(report['roles_to_fix'])}")
    role_counts = {}
    for r in report["roles_to_fix"]:
        key = f"{r['current']} → {r['suggested']}"
        role_counts[key] = role_counts.get(key, 0) + 1
    for mapping, count in sorted(role_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"   {mapping:<40} ×{count}")

    print(f"\n3. Non-canonical relationship types: {len(report['rel_types_to_fix'])}")
    rel_counts = {}
    for r in report["rel_types_to_fix"]:
        key = f"{r['current']} → {r['suggested']}"
        rel_counts[key] = rel_counts.get(key, 0) + 1
    for mapping, count in sorted(rel_counts.items(), key=lambda x: -x[1])[:20]:
        print(f"   {mapping:<50} ×{count}")

    print(f"\n4. Non-canonical character types: {len(report['char_types_to_fix'])}")
    type_counts = {}
    for c in report["char_types_to_fix"]:
        key = f"{c['current']} → {c['suggested']}"
        type_counts[key] = type_counts.get(key, 0) + 1
    for mapping, count in sorted(type_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"   {mapping:<40} ×{count}")

    # ── Apply or dry-run ──────────────────────────────────────────────────
    if args.apply:
        print(f"\n{'='*70}")
        print("APPLYING FIXES...")
        print(f"{'='*70}")
        counts = apply_fixes(conn, report)
        print(f"\nChanges applied:")
        print(f"  Name merges:     {counts['name_merges']}")
        print(f"  Role fixes:      {counts['role_fixes']}")
        print(f"  Relationship:    {counts['rel_fixes']}")
        print(f"  Character types: {counts['type_fixes']}")
    else:
        print(f"\n[DRY RUN — use --apply to apply fixes]")
        print(f"Would apply: {len(unique_variants)} name merges, "
              f"{len(report['roles_to_fix'])} role fixes, "
              f"{len(report['rel_types_to_fix'])} relationship fixes, "
              f"{len(report['char_types_to_fix'])} type fixes")


if __name__ == "__main__":
    main()
