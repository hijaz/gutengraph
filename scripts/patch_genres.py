#!/usr/bin/env python
"""
Patch single-character Genre nodes caused by gemma4 returning a bare string
("Poetry") instead of an array (["Poetry"]) for the genre field.

Python iterates over a bare string, so "Poetry" → MERGE for each of
"P", "o", "e", "t", "r", "y" as separate Genre nodes.

Fix strategy:
  1. Find every book linked to a single-char Genre node
  2. Ask gemma4 for that book's genre using only its title — fast, no full text
  3. Delete the bad Genre nodes and their edges
  4. Insert correct Genre nodes and BELONGS_TO edges

This demonstrates a useful pattern: graph repair via targeted LLM re-query,
exploiting the fact that MERGE makes all graph writes idempotent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import httpx
import kuzu
from gutengraph.config import get_settings

_PROMPT = """\
What is the literary genre of the book titled "{title}"?
Return ONLY valid JSON with no prose: {{"genre": ["genre1", "genre2"]}}
Use 1-2 specific labels such as "Gothic Horror", "Maritime Adventure", \
"Victorian Novel", "Philosophy", "Dystopian Fiction", "Epic Poetry", etc."""


def main() -> None:
    settings = get_settings()
    db_path = settings.kuzu_db_path

    if not Path(db_path).exists():
        print(f"KùzuDB not found at {db_path}")
        sys.exit(1)

    conn = kuzu.Connection(kuzu.Database(db_path))

    # ── 1. Find affected books ────────────────────────────────────────────────
    res = conn.execute("MATCH (g:Genre) RETURN g.name")
    single_char_genres = set()
    while res.has_next():
        name = res.get_next()[0]
        if name and len(name) == 1:
            single_char_genres.add(name)

    if not single_char_genres:
        print("No single-character Genre nodes found — nothing to patch.")
        return

    print(f"Single-char genre nodes: {sorted(single_char_genres)}\n")

    # Build a parameterised WHERE clause — avoids f-string injection
    placeholders = ", ".join(f"$g{i}" for i in range(len(single_char_genres)))
    params = {f"g{i}": v for i, v in enumerate(sorted(single_char_genres))}

    res = conn.execute(
        f"MATCH (b:Book)-[:BELONGS_TO]->(g:Genre) "
        f"WHERE g.name IN [{placeholders}] "
        f"RETURN DISTINCT b.gutenberg_id, b.title",
        parameters=params,
    )
    affected: list[dict] = []
    while res.has_next():
        row = res.get_next()
        affected.append({"id": row[0], "title": row[1]})

    print(f"Affected books: {len(affected)}")
    for b in affected:
        print(f"  [{b['id']}] {b['title']}")

    # ── 2. Ask gemma4 for correct genres ──────────────────────────────────────
    print(f"\nQuerying {settings.extraction_llm_model} for genres…\n")
    fixed: dict[int, list[str]] = {}

    with httpx.Client(timeout=60) as http:
        for book in affected:
            try:
                resp = http.post(
                    f"{settings.extraction_ollama_url}/api/generate",
                    json={
                        "model":   settings.extraction_llm_model,
                        "prompt":  _PROMPT.format(title=book["title"]),
                        "stream":  False,
                        "format":  "json",
                        "options": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
                data    = json.loads(resp.json().get("response", "{}"))
                genres  = data.get("genre", [])
                if isinstance(genres, str):
                    genres = [genres]
                genres = [g.strip() for g in genres if g.strip()]
            except Exception as exc:
                print(f"  WARNING: gemma4 call failed for {book['title']}: {exc}")
                genres = []

            fixed[book["id"]] = genres
            print(f"  {book['title'][:55]:55} → {genres}")

    # ── 3. Delete bad Genre nodes and their edges ─────────────────────────────
    print("\nDeleting broken genre data…")
    conn.execute(
        f"MATCH (b:Book)-[r:BELONGS_TO]->(g:Genre) "
        f"WHERE g.name IN [{placeholders}] DELETE r",
        parameters=params,
    )
    conn.execute(
        f"MATCH (g:Genre) WHERE g.name IN [{placeholders}] DELETE g",
        parameters=params,
    )

    # ── 4. Insert correct Genre nodes and edges ───────────────────────────────
    print("Inserting corrected genres…")
    patched_books = 0
    for book_id, genres in fixed.items():
        if not genres:
            print(f"  WARNING: no genres returned for book {book_id} — skipping")
            continue
        for genre in genres:
            conn.execute("MERGE (g:Genre {name: $name})", parameters={"name": genre})
            conn.execute(
                "MATCH (b:Book {gutenberg_id: $id}), (g:Genre {name: $name}) "
                "MERGE (b)-[:BELONGS_TO]->(g)",
                parameters={"id": book_id, "name": genre},
            )
        patched_books += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    res = conn.execute("MATCH (g:Genre) RETURN g.name ORDER BY g.name")
    all_genres: list[str] = []
    while res.has_next():
        all_genres.append(res.get_next()[0])

    print(f"\nDone — patched {patched_books} books.")
    print(f"Genre nodes now in graph ({len(all_genres)}): {all_genres}")


if __name__ == "__main__":
    main()
