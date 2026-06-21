#!/usr/bin/env python
"""
Knowledge graph visualizations comparing the 4 extracted books.

These are uniquely graph-powered — vector search cannot produce:
  - Character relationship networks with typed edges
  - Cross-book theme/atmosphere/motivation comparisons
  - Character degree centrality rankings
  - Relationship type distributions per book
"""
from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import kuzu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np

from gutengraph.config import get_settings

OUTPUT_DIR = Path(__file__).parent.parent / "docs" / "viz"
BOOKS = {
    2701: ("Moby Dick", "#1f77b4"),
    1342: ("Pride & Prejudice", "#ff7f0e"),
    84: ("Frankenstein", "#2ca02c"),
    58169: ("Hegel", "#d62728"),
}
CANONICAL_RELS = {"ally","enemy","friend","family","crew","captain_of","hunts","loves","mentor","rivalry","serves","owns","confronts","commands","other"}

settings = get_settings()
db = kuzu.Database(settings.kuzu_db_path)
conn = kuzu.Connection(db)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_rows(q, params=None):
    res = conn.execute(q, parameters=params or {})
    rows, cols = [], res.get_column_names()
    while res.has_next():
        rows.append(tuple(res.get_next()))
    return rows, cols


# ═══════════════════════════════════════════════════════════════════════════
# 1. CHARACTER RELATIONSHIP NETWORKS
# ═══════════════════════════════════════════════════════════════════════════

def plot_character_network(bid: int, title: str, color: str):
    rows, _ = get_rows("""
        MATCH (a:Character)-[r:RELATED_TO]->(b:Character)
        WHERE a.gutenberg_id = $bid
        RETURN a.name, r.relationship_type, b.name
    """, {"bid": bid})

    if not rows:
        return

    G = nx.DiGraph()
    edge_colors = []
    for a, rel, b in rows:
        a, rel, b = str(a), str(rel), str(b)
        G.add_edge(a, b, type=rel)
        edge_colors.append(rel)

    # Node sizing: degree centrality
    centrality = nx.degree_centrality(G)
    node_sizes = [centrality.get(n, 0.1) * 3000 + 300 for n in G.nodes()]

    # Role-based node colors
    role_rows, _ = get_rows("""
        MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
        RETURN ch.name, ch.role
    """, {"bid": bid})
    role_map = {str(n): str(r) for n, r in role_rows}
    role_colors = {"protagonist": "#ff4444", "antagonist": "#444444",
                   "supporting": "#4488ff", "N/A": "#cccccc"}
    node_colors = [role_colors.get(role_map.get(n, ""), "#cccccc") for n in G.nodes()]

    fig, ax = plt.subplots(figsize=(14, 12))
    pos = nx.spring_layout(G, k=2, iterations=30, seed=42)

    # Draw edges colored by relationship type
    rel_types = sorted(set(str(r) for _, r, _ in rows))
    rel_cmap = plt.cm.tab20
    for i, rt in enumerate(rel_types):
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("type") == rt]
        if edges:
            nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax,
                                   edge_color=[rel_cmap(i % 20)],
                                   alpha=0.5, arrows=True, arrowsize=8,
                                   connectionstyle="arc3,rad=0.1")

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7,
                            font_family="sans-serif")

    # Legends
    role_handles = [mpatches.Patch(color=c, label=r) for r, c in role_colors.items()
                    if any(role_map.get(n) == r for n in G.nodes())]
    rel_handles = [plt.Line2D([0],[0], color=rel_cmap(i%20), lw=2, label=rt)
                   for i, rt in enumerate(rel_types[:12])]

    ax.legend(handles=role_handles + rel_handles, fontsize=7,
              loc="lower left", ncol=2)
    ax.set_title(f"Character Network: {title}\n({len(G.nodes())} characters, {len(G.edges())} relationships)",
                 fontsize=14)
    ax.axis("off")

    path = OUTPUT_DIR / f"network_{bid}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. CROSS-BOOK THEME COMPARISON (Heatmap)
# ═══════════════════════════════════════════════════════════════════════════

def plot_theme_heatmap():
    book_data = {}
    all_themes = set()

    for bid, (title, _) in BOOKS.items():
        rows, _ = get_rows("""
            MATCH (b:Book {gutenberg_id: $bid})-[:HAS_THEME]->(t:Theme)
            RETURN t.label
        """, {"bid": bid})
        themes = [str(r[0]) for r in rows]
        book_data[title] = Counter(themes)
        all_themes.update(themes)

    # Select top themes by total frequency
    theme_freq = Counter()
    for c in book_data.values():
        theme_freq.update(c)
    top_themes = [t for t, _ in theme_freq.most_common(25)]

    # Build matrix
    titles = [t for t, _ in BOOKS.values()]
    matrix = np.zeros((len(titles), len(top_themes)))
    for i, title in enumerate(titles):
        for j, theme in enumerate(top_themes):
            matrix[i][j] = book_data.get(title, Counter()).get(theme, 0)

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(top_themes)))
    ax.set_xticklabels(top_themes, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(titles)))
    ax.set_yticklabels(titles, fontsize=11)
    ax.set_title("Theme Presence Across Books (Graph-derived)", fontsize=14)

    # Annotate cells
    for i in range(len(titles)):
        for j in range(len(top_themes)):
            if matrix[i][j] > 0:
                ax.text(j, i, int(matrix[i][j]), ha="center", va="center",
                        fontsize=7, fontweight="bold")

    plt.colorbar(im, ax=ax, label="Theme occurrences")
    fig.tight_layout()
    path = OUTPUT_DIR / "theme_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════════════════════════════════════
# 3. MOTIVATION AND ROLE DISTRIBUTION (Stacked Bar)
# ═══════════════════════════════════════════════════════════════════════════

def plot_character_distributions():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    titles = []
    role_data = {}
    type_data = {}
    motiv_data = {}

    for bid, (title, _) in BOOKS.items():
        titles.append(title)

        rows, _ = get_rows("""
            MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
            RETURN ch.role, COUNT(ch) AS n ORDER BY n DESC
        """, {"bid": bid})
        role_data[title] = {str(r): n for r, n in rows if r}

        rows, _ = get_rows("""
            MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
            RETURN ch.character_type, COUNT(ch) AS n ORDER BY n DESC
        """, {"bid": bid})
        type_data[title] = {str(r): n for r, n in rows if r}

        rows, _ = get_rows("""
            MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid})
            RETURN ch.motivation, COUNT(ch) AS n ORDER BY n DESC
        """, {"bid": bid})
        motiv_data[title] = {str(r): n for r, n in rows if r and str(r) not in ("unknown","other","N/A","")}

    # Role distribution
    all_roles = sorted(set().union(*[d.keys() for d in role_data.values()]))
    x = np.arange(len(titles))
    bottom = np.zeros(len(titles))
    colors = plt.cm.Set2
    for i, role in enumerate(all_roles):
        vals = [role_data[t].get(role, 0) for t in titles]
        axes[0].bar(x, vals, bottom=bottom, label=role, color=colors(i % 8))
        bottom += vals
    axes[0].set_title("Character Roles")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    axes[0].legend(fontsize=7)

    # Type distribution
    all_types = sorted(set().union(*[d.keys() for d in type_data.values()]))
    bottom = np.zeros(len(titles))
    for i, ctype in enumerate(all_types):
        vals = [type_data[t].get(ctype, 0) for t in titles]
        axes[1].bar(x, vals, bottom=bottom, label=ctype, color=colors(i % 8))
        bottom += vals
    axes[1].set_title("Character Types")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    axes[1].legend(fontsize=7)

    # Motivation distribution (top 8)
    all_motivs = sorted(set().union(*[d.keys() for d in motiv_data.values()]))
    motiv_totals = Counter()
    for d in motiv_data.values():
        motiv_totals.update(d)
    top_motivs = [m for m, _ in motiv_totals.most_common(8)]
    filtered = {t: {m: motiv_data[t].get(m, 0) for m in top_motivs} for t in titles}
    bottom = np.zeros(len(titles))
    for i, motiv in enumerate(top_motivs):
        vals = [filtered[t].get(motiv, 0) for t in titles]
        axes[2].bar(x, vals, bottom=bottom, label=motiv, color=colors(i % 8))
        bottom += vals
    axes[2].set_title("Character Motivations (Top 8)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    axes[2].legend(fontsize=7)

    fig.suptitle("Character Profiling Across Books (Graph-derived)", fontsize=14, y=1.02)
    fig.tight_layout()
    path = OUTPUT_DIR / "character_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════════════════════════════════════
# 4. RELATIONSHIP TYPE DISTRIBUTION (Grouped Bar)
# ═══════════════════════════════════════════════════════════════════════════

def plot_relationship_distributions():
    fig, ax = plt.subplots(figsize=(14, 6))

    titles = []
    rel_counts = {}

    for bid, (title, _) in BOOKS.items():
        titles.append(title)
        rows, _ = get_rows("""
            MATCH (a:Character)-[r:RELATED_TO]->(b:Character)
            WHERE a.gutenberg_id = $bid
            RETURN r.relationship_type, COUNT(r) AS n ORDER BY n DESC
        """, {"bid": bid})
        rel_counts[title] = {str(r): n for r, n in rows if r}

    all_rels = sorted(CANONICAL_RELS & set().union(*[d.keys() for d in rel_counts.values()]))
    x = np.arange(len(all_rels))
    width = 0.2

    for i, (title, color) in enumerate([(t, c) for _, (t, c) in BOOKS.items()]):
        vals = [rel_counts[title].get(r, 0) for r in all_rels]
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width, label=title, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(all_rels, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Number of relationships")
    ax.set_title("Relationship Type Distribution Across Books (Graph-derived)", fontsize=14)
    ax.legend(fontsize=10)

    fig.tight_layout()
    path = OUTPUT_DIR / "relationship_types.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════════════════════════════════════
# 5. GRAPH STRUCTURE SUMMARY (Radar/Spider)
# ═══════════════════════════════════════════════════════════════════════════

def plot_graph_summary():
    metrics = ["Characters", "Locations", "Objects", "Relationships", "Themes", "Concepts"]
    data = {}

    for bid, (title, _) in BOOKS.items():
        chars, _ = get_rows("MATCH (ch:Character)-[:APPEARS_IN]->(b:Book {gutenberg_id: $bid}) RETURN COUNT(ch)", {"bid": bid})
        locs, _ = get_rows("MATCH (l:Location {gutenberg_id: $bid}) RETURN COUNT(l)", {"bid": bid})
        objs, _ = get_rows("MATCH (o:Object {gutenberg_id: $bid}) RETURN COUNT(o)", {"bid": bid})
        rels, _ = get_rows("MATCH (a:Character)-[r:RELATED_TO]->(b:Character) WHERE a.gutenberg_id=$bid RETURN COUNT(r)", {"bid": bid})
        themes, _ = get_rows("MATCH (b:Book {gutenberg_id: $bid})-[:HAS_THEME]->(:Theme) RETURN COUNT(*)", {"bid": bid})
        concepts, _ = get_rows("MATCH (b:Book {gutenberg_id: $bid})-[:EXPLORES]->(:Concept) RETURN COUNT(*)", {"bid": bid})

        data[title] = [chars[0][0], locs[0][0], objs[0][0], rels[0][0], themes[0][0], concepts[0][0]]

    # Normalize for radar (0-1 scale)
    max_vals = [max(data[t][i] for t in data) for i in range(len(metrics))]
    normalized = {t: [v / max(mv, 1) for v, mv in zip(vals, max_vals)] for t, vals in data.items()}

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    for (title, color) in [(t, c) for _, (t, c) in BOOKS.items()]:
        vals = normalized[title] + normalized[title][:1]
        ax.fill(angles, vals, alpha=0.15, color=color)
        ax.plot(angles, vals, "o-", linewidth=2, label=title, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_yticklabels([])
    ax.set_title("Knowledge Graph Structure Comparison\n(normalized per dimension)", fontsize=14, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    # Add raw counts as annotation
    annotation = "\n".join(
        f"{title}: {data[title]}" for title in [t for t, _ in BOOKS.values()]
    )
    fig.text(0.02, 0.02, f"Raw counts:\n{annotation}", fontsize=7, family="monospace")

    fig.tight_layout()
    path = OUTPUT_DIR / "graph_summary_radar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Building visualizations...\n")

    print("1. Character relationship networks:")
    for bid, (title, color) in BOOKS.items():
        print(f"  {title}...", end=" ")
        plot_character_network(bid, title, color)

    print("\n2. Cross-book theme heatmap:")
    plot_theme_heatmap()

    print("\n3. Character distribution charts:")
    plot_character_distributions()

    print("\n4. Relationship type comparison:")
    plot_relationship_distributions()

    print("\n5. Graph structure radar:")
    plot_graph_summary()

    print(f"\n✓ All visualizations saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
