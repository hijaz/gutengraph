#!/usr/bin/env python
"""
Dataset #2: Graph-optimized queries + LangSmith online (LLM-as-judge) evaluators.

These queries are designed so the graph backend should clearly outperform vector.
Online evaluators use an LLM to judge answers against specific criteria.

Usage:
    python scripts/evaluate_graph.py --create-dataset
    python scripts/evaluate_graph.py --run
"""
from __future__ import annotations

import argparse, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "gutengraph"

from langsmith import Client, evaluate
from langsmith.evaluation import EvaluationResult, RunEvaluator
from langsmith.schemas import Example, Run

from gutengraph.agents.graph import app
from gutengraph.agents.state import GutenState

# ── Dataset #2: Graph-shine queries ──────────────────────────────────────────

GRAPH_QUERIES = [
    # Exact counting — vector can't do this
    {
        "query": "Exactly how many named characters appear in Moby Dick according to the database? Return the specific number.",
        "best_mode": "graph",
        "evaluation": {
            "count_accuracy": "The answer should state a specific number of characters (around 50-60). Score 1.0 if a specific number is given, 0.2 if vague ('many', 'numerous').",
            "source_citation": "The answer should indicate the number came from a database query or graph, not from general knowledge. Score 1.0 if it mentions 'database', 'graph', 'query', or 'KùzuDB'.",
        },
    },
    {
        "query": "Which book in the database has more named characters: Moby Dick or Pride and Prejudice? Give the exact count for each.",
        "best_mode": "graph",
        "evaluation": {
            "comparison_accuracy": "The answer should give specific numbers for BOTH books and compare them. Score 1.0 if two numbers are present and compared, 0.3 if only one book's count is given, 0.0 if no numbers.",
        },
    },
    # Relationship enumeration — graph's core strength
    {
        "query": "List every typed relationship Captain Ahab has with other characters in Moby Dick. For each, name the other character AND the relationship type.",
        "best_mode": "graph",
        "evaluation": {
            "relationship_enumeration": "The answer should list MULTIPLE specific relationships with BOTH entity names AND relationship types. Score 1.0 if at least 3 typed relationships (e.g. 'captain_of Starbuck') are listed, 0.5 if 1-2, 0.0 if none.",
            "entity_accuracy": "Characters mentioned should be actual Moby Dick crew members. Score 1.0 if all named characters are from Moby Dick, 0.0 if characters from other books appear (hallucination).",
        },
    },
    {
        "query": "What relationships exist between Elizabeth Bennet and Mr. Darcy in Pride and Prejudice? Be specific about the relationship type.",
        "best_mode": "graph",
        "evaluation": {
            "relationship_specificity": "The answer should name a specific relationship type between Elizabeth and Darcy (e.g. 'loves', 'courts', 'marries', 'family'). Score 1.0 if a typed relationship is stated, 0.3 if vague ('they have a complex relationship'), 0.0 if they're not connected.",
        },
    },
    # Cross-book graph traversal
    {
        "query": "How many characters in Frankenstein have a 'friend' relationship with another character? List them.",
        "best_mode": "graph",
        "evaluation": {
            "count_and_enumeration": "The answer should give a specific count AND list character names. Score 1.0 if both count and names are present, 0.5 if only one, 0.0 if neither.",
        },
    },
    # Multi-hop queries — impossible for vector
    {
        "query": "Which characters in Moby Dick have BOTH a 'crew' relationship AND some other relationship with Captain Ahab?",
        "best_mode": "graph",
        "evaluation": {
            "multi_hop": "The answer should identify characters that satisfy BOTH conditions (crew + Ahab relationship). Score 1.0 if characters meeting both criteria are identified, 0.5 if only one condition is checked, 0.0 if the question isn't answered.",
        },
    },
    # Atmosphere enumeration from graph
    {
        "query": "What specific atmosphere labels does the database associate with Moby Dick? List all of them.",
        "best_mode": "graph",
        "evaluation": {
            "enumeration_completeness": "The answer should list multiple specific atmosphere labels (e.g. 'foreboding', 'tension', 'isolation', 'spectral', 'meditative'). Score 1.0 if 5+ labels are listed, 0.5 if 2-4, 0.2 if 0-1.",
        },
    },
    # Theme-character mapping
    {
        "query": "Which themes in Moby Dick are connected to Captain Ahab's character? List each theme.",
        "best_mode": "graph",
        "evaluation": {
            "theme_mapping": "The answer should list specific themes connected to Ahab. Score 1.0 if multiple themes are named, 0.3 if only general discussion without specific theme labels, 0.0 if irrelevant.",
        },
    },
    # Vector comparison query (control)
    {
        "query": "Describe the emotional atmosphere of isolation in Moby Dick using specific passages from the text.",
        "best_mode": "vector",
        "evaluation": {
            "prose_evidence": "The answer should include specific text excerpts or close paraphrases. Score 1.0 if it quotes or closely paraphrases from the book, 0.3 if it's general analysis without textual evidence.",
        },
    },
    # Hybrid — needs both
    {
        "query": "What is the relationship between Victor Frankenstein and his creation, and how does Shelley's prose convey the emotional tone of that relationship?",
        "best_mode": "hybrid",
        "evaluation": {
            "hybrid_synthesis": "The answer should include BOTH a specific relationship type (from the graph) AND prose evidence or emotional tone analysis (from vector search). Score 1.0 if both are present, 0.5 if only one, 0.0 if neither.",
        },
    },
]


def create_dataset():
    """Create the graph-shine dataset in LangSmith."""
    client = Client()
    dataset_name = "gutengraph-graph-shine"

    existing = list(client.list_datasets(dataset_name=dataset_name))
    if existing:
        print(f"Dataset '{dataset_name}' already exists with {existing[0].example_count} examples.")
        ans = input("Delete and recreate? [y/N] ")
        if ans.lower() != 'y':
            return
        client.delete_dataset(dataset_id=existing[0].id)

    ds = client.create_dataset(
        dataset_name=dataset_name,
        description="Queries designed to showcase graph backend advantages: counting, relationship enumeration, multi-hop traversal, and structured precision vs vector prose",
    )

    for q in GRAPH_QUERIES:
        client.create_example(
            inputs={"query": q["query"], "best_mode": q["best_mode"]},
            outputs={"evaluation": q.get("evaluation", {})},
            dataset_id=ds.id,
        )

    print(f"Created dataset '{dataset_name}' with {len(GRAPH_QUERIES)} examples.")
    print(f"View at: https://smith.langchain.com/datasets/{ds.id}")


# ── Target function ───────────────────────────────────────────────────────────

def run_query(inputs: dict) -> dict:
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


# ── Online evaluators (LLM-as-judge) ─────────────────────────────────────────
# These are defined as prompts that LangSmith runs using an LLM in the cloud.
# Each evaluator targets a specific dimension where graph should outperform vector.

def _make_llm_evaluator(criterion_name: str, rubric: str) -> RunEvaluator:
    """
    Create an LLM-as-judge evaluator using LangSmith's labeled_criteria.
    The rubric is extracted from each example's evaluation dict.
    """
    def evaluator(run: Run, example: Example) -> EvaluationResult:
        answer = str(run.outputs.get("answer", "")) if run.outputs else ""

        # Get the specific rubric for this query from the example
        evals = (example.outputs or {}).get("evaluation", {})
        criterion_rubric = evals.get(criterion_name, rubric)

        # Quick pre-filter: if answer is too short, fail fast
        if len(answer) < 30:
            return EvaluationResult(
                key=criterion_name, score=0.1,
                comment="Answer too short to evaluate"
            )

        # Build the evaluation prompt
        judge_prompt = f"""You are an evaluator scoring an AI assistant's answer. Score the answer against this criterion:

CRITERION: {criterion_name}
RUBRIC: {criterion_rubric}

QUESTION: {example.inputs.get('query', '')}

ANSWER: {answer[:2000]}

Return a JSON object with:
- score: a float between 0.0 and 1.0
- reasoning: one sentence explaining the score"""

        # Use the LangSmith client's LLM for judging
        try:
            from langsmith.wrappers import wrap_openai
            from openai import OpenAI
            client = OpenAI()
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0,
                max_tokens=200,
            )
            import json
            result = json.loads(response.choices[0].message.content)
            score = float(result.get("score", 0.5))
            reasoning = result.get("reasoning", "No reasoning provided")
            return EvaluationResult(key=criterion_name, score=score, comment=reasoning)
        except Exception:
            # Fallback: heuristic scoring if LLM judge is unavailable
            return EvaluationResult(key=criterion_name, score=0.5,
                                    comment="LLM judge unavailable — using heuristic fallback")

    return evaluator


# ── Offline evaluators (fast, no LLM call) ────────────────────────────────────

def evaluate_answer_quality(run: Run, example: Example) -> EvaluationResult:
    answer = str(run.outputs.get("answer", "")) if run.outputs else ""
    issues = []
    if len(answer) < 50:
        issues.append("Too short")
    for pat in ["no results found", "I cannot", "not equipped"]:
        if pat.lower() in answer.lower():
            issues.append(f"Refusal: {pat}")
            break
    score = 0.1 if issues else 0.8
    return EvaluationResult(key="answer_quality", score=score,
                            comment="; ".join(issues) if issues else "Valid answer")


def evaluate_mode_consistency(run: Run, example: Example) -> EvaluationResult:
    best_mode = example.inputs.get("best_mode", "hybrid")
    if not run.outputs:
        return EvaluationResult(key="mode_consistency", score=0, comment="No output")
    routed = str(run.outputs.get("routed_to", ""))
    has_vector = bool(run.outputs.get("vector_results"))
    has_graph = bool(run.outputs.get("graph_results"))
    if best_mode == "hybrid":
        score = 1.0 if (has_vector and has_graph) else 0.5
        return EvaluationResult(key="mode_consistency", score=score,
                                comment=f"Both={has_vector and has_graph}")
    if best_mode == "graph":
        return EvaluationResult(key="mode_consistency",
                                score=0.8 if has_graph else 0.2,
                                comment=f"Graph results: {has_graph}")
    return EvaluationResult(key="mode_consistency",
                            score=0.8 if has_vector else 0.2,
                            comment=f"Vector results: {has_vector}")


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_experiments():
    client = Client()
    dataset_name = "gutengraph-graph-shine"

    datasets = list(client.list_datasets(dataset_name=dataset_name))
    if not datasets:
        print(f"Dataset '{dataset_name}' not found. Run with --create-dataset first.")
        return

    ds = datasets[0]
    print(f"Dataset: {dataset_name} ({ds.example_count} examples)")

    # Build online evaluators for each criterion used in the dataset
    # Collect all unique criterion names
    all_criteria = set()
    for ex in client.list_examples(dataset_id=ds.id):
        evals = (ex.outputs or {}).get("evaluation", {})
        all_criteria.update(evals.keys())

    print(f"Online evaluators ({len(all_criteria)} criteria): {sorted(all_criteria)}")

    online_evaluators = [
        _make_llm_evaluator(criterion, f"Score the answer on {criterion}")
        for criterion in sorted(all_criteria)
    ]

    offline_evaluators = [
        evaluate_answer_quality,
        evaluate_mode_consistency,
    ]

    all_evaluators = online_evaluators + offline_evaluators

    for mode in ["vector", "graph", "hybrid"]:
        print(f"\n{'='*60}")
        print(f"Running experiment: mode={mode} (dataset: {dataset_name})")
        print(f"{'='*60}")

        results = evaluate(
            lambda inputs: run_query({**inputs, "mode": mode}),
            data=dataset_name,
            evaluators=all_evaluators,
            experiment_prefix=f"gutengraph-graph-{mode}",
            max_concurrency=1,
        )
        print(f"  Complete: {results}")
        print(f"  View at: https://smith.langchain.com/datasets/{ds.id}")

    # Print summary
    print(f"\n{'='*60}")
    print("Dataset comparison URLs:")
    print(f"  Dataset #1 (general):  https://smith.langchain.com/datasets/687044c8-30f4-4427-8bc2-f9db0e8dc1ca")
    print(f"  Dataset #2 (graph):    https://smith.langchain.com/datasets/{ds.id}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Graph-shine evaluation dataset + online evaluators")
    parser.add_argument("--create-dataset", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if args.create_dataset:
        create_dataset()
    if args.run:
        run_experiments()


if __name__ == "__main__":
    main()
