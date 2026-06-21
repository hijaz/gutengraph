#!/usr/bin/env python
"""
Story arc visualizations — emotional trajectory of each book derived from
vector store chunks in reading order with sentiment analysis.

Combines: vector data (chunk text + order) + graph data (character appearances)
to show what neither can show alone.
"""
from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import kuzu
import lancedb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.ndimage import gaussian_filter1d

from gutengraph.config import get_settings

OUTPUT_DIR = Path(__file__).parent.parent / "docs" / "viz"
BOOKS = {
    2701: ("Moby Dick", "#1f77b4"),
    1342: ("Pride & Prejudice", "#ff7f0e"),
    84: ("Frankenstein", "#2ca02c"),
    # Hegel excluded — philosophy doesn't have a narrative arc
}

settings = get_settings()
analyzer = SentimentIntensityAnalyzer()

# ── Load chunks from LanceDB ─────────────────────────────────────────────────

db = lancedb.connect(settings.local_lancedb_path)
tbl = db.open_table("book_chunks")

# Get all chunks for our books, sorted by (gutenberg_id, chunk_index)
all_chunks = tbl.search().limit(200000).to_arrow()
gids = all_chunks.column('gutenberg_id').to_pylist()
indices = all_chunks.column('chunk_index').to_pylist()
texts = [all_chunks.column('text')[i].as_py() for i in range(len(all_chunks))]

# Group by book
book_chunks = defaultdict(list)
for gid, idx, text in zip(gids, indices, texts):
    if gid in BOOKS:
        book_chunks[gid].append((idx, str(text)))

# Sort each book by chunk_index
for gid in book_chunks:
    book_chunks[gid].sort()

# ── Graph data: character mentions per chunk ─────────────────────────────────

kdb = kuzu.Database(settings.kuzu_db_path)
conn = kuzu.Connection(kdb)

def get_characters_for_book(bid: int) -> list[str]:
    rows = []
    res = conn.execute("""
        MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
        RETURN ch.name
    """, parameters={"bid": bid})
    while res.has_next():
        rows.append(str(res.get_next()[0]))
    return rows

book_characters = {bid: get_characters_for_book(bid) for bid in BOOKS}

# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_story_arc(bid: int, title: str, color: str):
    chunks = book_chunks.get(bid, [])
    if not chunks:
        return

    # Skip TOC/front matter: find first chunk that looks like narrative
    # (no "CHAPTER" followed by a long list, has dialogue or prose patterns)
    start_idx = 0
    for i, (_, text) in enumerate(chunks):
        words = text.split()
        # Skip chunks that are mostly chapter listings (many CHAPTER mentions)
        chapter_count = text.count("CHAPTER")
        if chapter_count > 3:
            start_idx = i + 1
        elif chapter_count <= 1 and len(words) > 100:
            # First real narrative chunk
            start_idx = max(start_idx, i)
            break

    chunks = chunks[start_idx:]
    if len(chunks) < 50:
        return

    # Compute sentiment for each chunk
    positions = []
    compounds = []
    pos_scores = []
    neg_scores = []
    char_mentions = defaultdict(list)

    characters = book_characters.get(bid, [])[:15]  # top 15 characters

    for i, (chunk_idx, text) in enumerate(chunks):
        s = analyzer.polarity_scores(str(text)[:1500])
        pos_pct = (i) / len(chunks) * 100
        positions.append(pos_pct)
        compounds.append(s['compound'])
        pos_scores.append(s['pos'])
        neg_scores.append(s['neg'])

        # Count character mentions
        for char in characters:
            if char.lower() in str(text).lower():
                char_mentions[char].append(pos_pct)

    # Smooth the compound scores
    smoothed = gaussian_filter1d(compounds, sigma=3)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                     gridspec_kw={'height_ratios': [3, 2]})

    # ── Top panel: Sentiment arc ────────────────────────────────────────
    ax1.fill_between(positions, smoothed, 0,
                     where=(np.array(smoothed) >= 0), color='#4caf50', alpha=0.3)
    ax1.fill_between(positions, smoothed, 0,
                     where=(np.array(smoothed) < 0), color='#f44336', alpha=0.3)
    ax1.plot(positions, smoothed, color=color, linewidth=2, label="Emotional valence")
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel("Sentiment (compound)", fontsize=12)
    ax1.set_title(f"Story Arc: {title}", fontsize=15)
    ax1.set_ylim(-1.0, 1.0)

    # Annotate peaks and valleys
    peak_idx = np.argmax(smoothed)
    valley_idx = np.argmin(smoothed)
    ax1.annotate(f"Peak: {smoothed[peak_idx]:.2f}",
                 xy=(positions[peak_idx], smoothed[peak_idx]),
                 xytext=(0, 15), textcoords="offset points",
                 fontsize=9, color="#4caf50", ha="center")
    ax1.annotate(f"Valley: {smoothed[valley_idx]:.2f}",
                 xy=(positions[valley_idx], smoothed[valley_idx]),
                 xytext=(0, -20), textcoords="offset points",
                 fontsize=9, color="#f44336", ha="center")

    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # ── Bottom panel: Character appearance timeline ─────────────────────
    # Show top 8 characters with most mentions
    char_freq = {c: len(pts) for c, pts in char_mentions.items() if len(pts) >= 3}
    top_chars = sorted(char_freq, key=char_freq.get, reverse=True)[:8]

    for i, char in enumerate(top_chars):
        pts = char_mentions[char]
        y_pos = i + 0.5
        ax2.scatter(pts, [y_pos] * len(pts), alpha=0.4, s=15,
                    color=plt.cm.tab10(i % 10))
        # Show presence range
        if pts:
            ax2.hlines(y=y_pos, xmin=min(pts), xmax=max(pts),
                      colors=plt.cm.tab10(i % 10), alpha=0.6, linewidth=2)

    ax2.set_yticks([i + 0.5 for i in range(len(top_chars))])
    ax2.set_yticklabels(top_chars, fontsize=9)
    ax2.set_xlabel("Position in book (%)", fontsize=12)
    ax2.set_title("Character Presence Timeline (from vector chunk mentions)", fontsize=12)
    ax2.set_xlim(0, 100)
    ax2.grid(alpha=0.2, axis='x')

    fig.tight_layout()
    path = OUTPUT_DIR / f"story_arc_{bid}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path} [{len(chunks)} chunks, {len(top_chars)} main chars]")


# ── Combined arcs overlay ────────────────────────────────────────────────────

def plot_combined_arcs():
    fig, ax = plt.subplots(figsize=(16, 6))

    for bid, (title, color) in BOOKS.items():
        chunks = book_chunks.get(bid, [])
        if not chunks:
            continue

        # Skip TOC
        start_idx = 0
        for i, (_, text) in enumerate(chunks):
            if text.count("CHAPTER") > 3:
                start_idx = i + 1
            elif text.count("CHAPTER") <= 1 and len(text.split()) > 100:
                start_idx = max(start_idx, i)
                break

        chunks = chunks[start_idx:]
        if len(chunks) < 50:
            continue

        compounds = []
        for _, text in chunks:
            s = analyzer.polarity_scores(str(text)[:1500])
            compounds.append(s['compound'])

        positions = np.linspace(0, 100, len(compounds))
        smoothed = gaussian_filter1d(compounds, sigma=5)
        # Normalize to percentage through book
        ax.plot(positions, smoothed, color=color, linewidth=2,
                label=f"{title} ({len(chunks)} chunks)", alpha=0.8)

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.4)
    ax.set_xlabel("Position in book (%)", fontsize=12)
    ax.set_ylabel("Emotional valence (smoothed)", fontsize=12)
    ax.set_title("Story Arcs Compared: Emotional Trajectories Across 3 Novels", fontsize=15)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)
    ax.set_ylim(-0.6, 0.6)

    fig.tight_layout()
    path = OUTPUT_DIR / "story_arcs_combined.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Computing story arcs...\n")

    for bid, (title, color) in BOOKS.items():
        print(f"  {title}...", end=" ")
        plot_story_arc(bid, title, color)

    print(f"\n  Combined comparison...", end=" ")
    plot_combined_arcs()

    print(f"\n✓ Done. Open {OUTPUT_DIR}/story_arc_*.png")

if __name__ == "__main__":
    main()
