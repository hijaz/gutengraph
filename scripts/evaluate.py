#!/usr/bin/env python
"""
LangSmith evaluation harness for GütenGraph.

Creates a dataset of diverse queries, runs them through all three modes
(vector/graph/hybrid), and scores with custom evaluators.

Usage:
    python scripts/evaluate.py --create-dataset    # create the dataset in LangSmith
    python scripts/evaluate.py --run               # run experiments
    python scripts/evaluate.py --create-dataset --run  # both
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Load .env for API keys
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "gutengraph"

from langsmith import Client, evaluate
from langsmith.evaluation import EvaluationResult, RunEvaluator
from langsmith.schemas import Example, Run

from gutengraph.agents.graph import app
from gutengraph.agents.state import GutenState

# ── Dataset definition ───────────────────────────────────────────────────────

# Each query is tagged with which mode(s) should work best and what to check.
QUERIES = [
    # Graph-optimized: structured, relational questions
    {
        "query": "Which characters appear in Moby Dick and what are their roles?",
        "best_mode": "graph",
        "checks": ["character_names", "role_assignment"],
        "reference_entities": ["Ishmael", "Captain Ahab", "Queequeg", "Starbuck"],
    },
    {
        "query": "How many characters in Pride and Prejudice are protagonists?",
        "best_mode": "graph",
        "checks": ["count_accuracy", "character_names"],
        "reference_entities": ["Elizabeth Bennet", "Mr. Darcy"],
    },
    {
        "query": "What relationships connect the characters in Frankenstein?",
        "best_mode": "graph",
        "checks": ["relationship_types"],
        "reference_entities": ["Victor Frankenstein", "Henry Clerval"],
    },
    # Vector-optimized: atmospheric, descriptive questions
    {
        "query": "Describe the atmosphere of obsession and isolation in Moby Dick",
        "best_mode": "vector",
        "checks": ["atmospheric_description", "text_evidence"],
    },
    {
        "query": "How is the theme of social class portrayed in Pride and Prejudice?",
        "best_mode": "vector",
        "checks": ["thematic_analysis", "text_evidence"],
    },
    {
        "query": "What is the mood and tone of Frankenstein's creation scene?",
        "best_mode": "vector",
        "checks": ["mood_description", "text_evidence"],
    },
    # Hybrid: needs both structure and atmosphere
    {
        "query": "What themes of revenge connect the characters in Moby Dick and how is this portrayed in the prose?",
        "best_mode": "hybrid",
        "checks": ["character_theme_links", "prose_evidence", "synthesis"],
        "reference_entities": ["Captain Ahab", "Moby Dick", "revenge", "vengeance"],
    },
    {
        "query": "How do the characters in Pride and Prejudice embody different attitudes toward marriage?",
        "best_mode": "hybrid",
        "checks": ["character_attitudes", "theme_links", "text_evidence"],
    },
    # ── Graph-shine queries: structured precision only graph can provide ──
    {
        "query": "How many named characters appear in Moby Dick? Give me a specific number.",
        "best_mode": "graph",
        "checks": ["exact_count", "numeric_answer"],
        "must_have": "a number",
    },
    {
        "query": "List all the specific relationships Captain Ahab has with other characters in Moby Dick. Name the other character and the relationship type for each.",
        "best_mode": "graph",
        "checks": ["relationship_enumeration", "typed_edges"],
        "reference_entities": ["Captain Ahab", "Starbuck", "captain_of", "enemy", "rivalry"],
    },
    {
        "query": "Which book has more named characters: Moby Dick or Pride and Prejudice? Give me the actual counts for both books.",
        "best_mode": "graph",
        "checks": ["cross_book_comparison", "numeric_answer"],
    },
    {
        "query": "What events does KùzuDB know about in Moby Dick and what caused them?",
        "best_mode": "graph",
        "checks": ["event_enumeration", "causality"],
    },
    {
        "query": "Find characters who appear in both Frankenstein and Moby Dick",
        "best_mode": "graph",
        "checks": ["cross_book", "empty_ok"],
    },
    # ── Hybrid-shine: needs BOTH structure and prose ──
    {
        "query": "What themes connect the characters in Moby Dick, and how does Melville's prose portray those themes? Name specific characters for each theme.",
        "best_mode": "hybrid",
        "checks": ["theme_character_links", "prose_evidence", "synthesis"],
        "reference_entities": ["Captain Ahab", "revenge", "obsession", "man vs. nature"],
    },
    {
        "query": "How does Victor Frankenstein's relationship with his creation differ from the relationships in Pride and Prejudice? Be specific about relationship types.",
        "best_mode": "hybrid",
        "checks": ["cross_book_thematic", "relationship_comparison"],
    },
]


def create_dataset():
    """Create or update the evaluation dataset in LangSmith."""
    client = Client()
    dataset_name = "gutengraph-queries"

    # Check if dataset exists
    existing = list(client.list_datasets(dataset_name=dataset_name))
    if existing:
        print(f"Dataset '{dataset_name}' already exists with {existing[0].example_count} examples.")
        ans = input("Delete and recreate? [y/N] ")
        if ans.lower() != 'y':
            print("Keeping existing dataset.")
            return
        client.delete_dataset(dataset_id=existing[0].id)
        print("Deleted. Recreating...")

    ds = client.create_dataset(
        dataset_name=dataset_name,
        description="Diverse literary queries for evaluating GütenGraph across vector/graph/hybrid modes",
    )

    for q in QUERIES:
        client.create_example(
            inputs={"query": q["query"], "best_mode": q["best_mode"]},
            outputs={
                "checks": q.get("checks", []),
                "reference_entities": q.get("reference_entities", []),
            },
            dataset_id=ds.id,
        )

    print(f"Created dataset '{dataset_name}' with {len(QUERIES)} examples.")
    print(f"View at: https://smith.langchain.com/datasets/{ds.id}")


def evaluate_relationship_precision(run: Run, example: Example) -> EvaluationResult:
    """Score whether the answer contains specific typed relationships (graph advantage).

    A graph answer can say 'Ahab is captain_of Starbuck' — a typed, directional fact.
    A vector answer can only say 'Ahab was the captain and Starbuck was his mate' —
    factually similar but not a typed edge. This evaluator rewards explicit
    relationship claims with both entities named.
    """
    answer = ""
    if run.outputs:
        answer = str(run.outputs.get("answer", ""))

    # Relationship indicator patterns: "X is Y of Z", "X serves as Y to Z", etc.
    rel_patterns = [
        r'(\w+(?:\s+\w+)?)\s+(?:is|was|as|serves\s+as)\s+(?:the\s+)?(\w+)\s+(?:of|to|for)\s+(\w+(?:\s+\w+)?)',  # "Ahab is captain of Pequod"
        r'(\w+(?:\s+\w+)?)\s+(\w+(?:s|es|ies))\s+(\w+(?:\s+\w+)?)',  # "Ahab commands Starbuck"
    ]

    import re
    found_rels = []
    for pat in rel_patterns:
        matches = re.findall(pat, answer, re.IGNORECASE)
        found_rels.extend(matches)

    # Also check for relationship-type keywords
    rel_keywords = ['captain_of', 'enemy of', 'rivalry with', 'ally of', 'friend of',
                    'mentor', 'crew of', 'family of', 'serves', 'commands']

    keyword_hits = sum(1 for kw in rel_keywords if kw.lower() in answer.lower())

    score = min(1.0, (len(found_rels) * 0.3 + keyword_hits * 0.15))
    comment = f"Found {len(found_rels)} relationship claims, {keyword_hits} keywords"

    return EvaluationResult(key="relationship_precision", score=score, comment=comment)


def evaluate_numeric_precision(run: Run, example: Example) -> EvaluationResult:
    """Check whether the answer contains specific numbers (counting ability — graph advantage)."""
    answer = ""
    if run.outputs:
        answer = str(run.outputs.get("answer", ""))

    import re
    numbers = re.findall(r'\b(\d+)\b', answer)
    # A graph answer to "how many characters" should have a specific number.
    # A vector answer says "numerous" or "many" — no number.
    has_number = len(numbers) > 0

    # Also penalize vague quantifiers
    vague = sum(1 for w in ['many', 'numerous', 'several', 'various', 'multiple']
                if w in answer.lower())

    if has_number and vague == 0:
        score = 0.9
        comment = f"Specific numbers found: {numbers[:5]}"
    elif has_number:
        score = 0.6
        comment = f"Numbers found: {numbers[:5]} but also vague: {vague} instances"
    else:
        score = 0.1
        comment = "No specific numbers — answer is qualitative, not quantitative"

    return EvaluationResult(key="numeric_precision", score=score, comment=comment)


# ── Custom evaluators ─────────────────────────────────────────────────────────

def _contains_entity(answer: str, entity: str) -> bool:
    """Check if entity name appears in the answer (case-insensitive)."""
    return entity.lower() in answer.lower()


def evaluate_entity_presence(run: Run, example: Example) -> EvaluationResult:
    """Score whether reference entities appear in the answer."""
    refs = example.outputs.get("reference_entities", []) if example.outputs else []
    if not refs:
        return EvaluationResult(key="entity_presence", score=None, comment="No reference entities")

    answer = ""
    if run.outputs:
        answer = str(run.outputs.get("answer", ""))
    found = [r for r in refs if _contains_entity(answer, r)]
    score = len(found) / len(refs) if refs else 1.0

    missing = [r for r in refs if r not in found]
    comment = f"Found {len(found)}/{len(refs)} entities"
    if missing:
        comment += f" — missing: {missing[:5]}"

    return EvaluationResult(key="entity_presence", score=score, comment=comment)


def evaluate_answer_quality(run: Run, example: Example) -> EvaluationResult:
    """Heuristic quality check: answer length, formatting, no error messages."""
    answer = ""
    if run.outputs:
        answer = str(run.outputs.get("answer", ""))

    issues = []

    # Too short suggests failure
    if len(answer) < 50:
        issues.append("Answer too short (< 50 chars)")

    # Generic refusal patterns
    refusal_patterns = [
        "no results found",
        "I cannot",
        "I am not able",
        "not equipped",
        "I don't have",
    ]
    for pat in refusal_patterns:
        if pat.lower() in answer.lower():
            issues.append(f"Refusal pattern: '{pat}'")
            break

    # Good signals
    has_citations = any(c in answer for c in ["Moby Dick", "Pride and Prejudice",
                                                "Frankenstein", "Melville", "Austen",
                                                "Shelley", "character", "atmosphere"])

    if not issues:
        score = 0.9 if has_citations else 0.6
        comment = "Answer looks valid"
        if has_citations:
            comment += " — cites sources"
    else:
        score = 0.2
        comment = "; ".join(issues)

    return EvaluationResult(key="answer_quality", score=score, comment=comment)


def evaluate_mode_consistency(run: Run, example: Example) -> EvaluationResult:
    """Check that the routing matches the expected best mode."""
    if not run.outputs:
        return EvaluationResult(key="mode_consistency", score=0, comment="No output")

    best_mode = example.inputs.get("best_mode", "hybrid")
    routed_to = str(run.outputs.get("routed_to", ""))

    # For hybrid: should have BOTH vector and graph results
    if best_mode == "hybrid":
        has_vector = bool(run.outputs.get("vector_results"))
        has_graph = bool(run.outputs.get("graph_results"))
        if has_vector and has_graph:
            return EvaluationResult(key="mode_consistency", score=1.0,
                                    comment="Both backends used ✓")
        elif has_vector or has_graph:
            return EvaluationResult(key="mode_consistency", score=0.5,
                                    comment=f"Only {'vector' if has_vector else 'graph'} used")
        else:
            return EvaluationResult(key="mode_consistency", score=0.0,
                                    comment="Neither backend returned results")

    # For single-mode: should have results from that backend
    if best_mode == "graph":
        has_results = bool(run.outputs.get("graph_results"))
    else:
        has_results = bool(run.outputs.get("vector_results"))

    return EvaluationResult(
        key="mode_consistency",
        score=0.8 if has_results else 0.2,
        comment=f"Expected {best_mode}, routed to {routed_to}, "
                f"has_results={has_results}"
    )


# ── Target function ───────────────────────────────────────────────────────────

def run_query(inputs: dict) -> dict:
    """Target function for LangSmith evaluate(). Runs one query through the graph."""
    mode = inputs.get("mode", "auto")
    query = inputs["query"]

    initial: GutenState = {
        "query":          query,
        "mode":           mode,  # type: ignore[typeddict-item]
        "routed_to":      "",
        "vector_results": [],
        "graph_results":  [],
        "cypher":         "",
        "answer":         "",
        "messages":       [],
    }

    result = app.invoke(initial)
    return {
        "answer":         result.get("answer", ""),
        "routed_to":      result.get("routed_to", ""),
        "cypher":         result.get("cypher", ""),
        "vector_results": result.get("vector_results", []),
        "graph_results":  result.get("graph_results", []),
    }


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_experiments():
    """Run all queries through all three modes and evaluate."""
    client = Client()
    dataset_name = "gutengraph-queries"

    datasets = list(client.list_datasets(dataset_name=dataset_name))
    if not datasets:
        print(f"Dataset '{dataset_name}' not found. Run with --create-dataset first.")
        return

    ds = datasets[0]
    print(f"Dataset: {dataset_name} ({ds.example_count} examples)")

    evaluators = [
        evaluate_entity_presence,
        evaluate_answer_quality,
        evaluate_mode_consistency,
        evaluate_relationship_precision,
        evaluate_numeric_precision,
    ]

    for mode in ["vector", "graph", "hybrid"]:
        print(f"\n{'='*60}")
        print(f"Running experiment: mode={mode}")
        print(f"{'='*60}")

        results = evaluate(
            lambda inputs: run_query({**inputs, "mode": mode}),
            data=dataset_name,
            evaluators=evaluators,
            experiment_prefix=f"gutengraph-{mode}",
            max_concurrency=1,  # single GPU, don't parallelize
        )

        print(f"  Results: {results}")
        print(f"  View at: https://smith.langchain.com")

    print(f"\n{'='*60}")
    print("All experiments complete.")
    print(f"Compare at: https://smith.langchain.com/datasets/{ds.id}")
    print(f"{'='*60}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LangSmith evaluation harness")
    parser.add_argument("--create-dataset", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if not args.create_dataset and not args.run:
        parser.print_help()
        return

    if args.create_dataset:
        create_dataset()

    if args.run:
        run_experiments()


if __name__ == "__main__":
    main()
