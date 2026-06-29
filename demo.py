"""One-command terminal demo of the Graph-Grounded RAG pipeline.

Requires a seeded Neo4j and OPENAI_API_KEY (see README). Modes:

    python demo.py                       # answer the curated hero questions
    python demo.py --compare             # plain LLM vs Graph-Grounded RAG, side by side
    python demo.py --briefing            # deterministic graph summary
    python demo.py "your own question"   # answer a single custom question
"""
from __future__ import annotations

import sys
import textwrap

from config import get_settings
from llm.graph_grounded_rag import GraphGroundedRAG

# Curated questions that show the graph's value (multi-hop + grounding).
HERO_QUESTIONS = [
    "Which customers are exposed to high-risk suppliers?",
    "Which products are affected if Asia Components Co fails?",
    "What are the single points of failure in the supply chain?",
    "What is Customer Exposure?",
]
# A question with no answer in the graph — used to show grounded abstention.
TRAP_QUESTION = "Which suppliers are based in Japan?"


def show(engine: GraphGroundedRAG, question: str) -> None:
    r = engine.answer(question)
    print("\n" + "=" * 78)
    print(f"Q: {question}")
    print("-" * 78)
    print(textwrap.fill(r.answer, 78))
    if r.cypher:
        print("\nGenerated Cypher:")
        print(textwrap.indent(r.cypher, "  "))


def show_compare(engine: GraphGroundedRAG, vanilla, question: str) -> None:
    print("\n" + "=" * 78)
    print(f"Q: {question}")
    print("-" * 78)
    print(f"{vanilla.name}:")
    print(textwrap.indent(textwrap.fill(vanilla.answer(question), 74), "  "))
    r = engine.answer(question)
    print(f"\nSame model + knowledge graph (Graph-Grounded RAG):")
    print(textwrap.indent(textwrap.fill(r.answer, 74), "  "))
    if r.cypher:
        print("  via Cypher: " + r.cypher.replace("\n", " "))


def run_briefing(engine: GraphGroundedRAG) -> None:
    from llm.briefing import graph_briefing

    print("\n" + "=" * 78)
    print("GRAPH BRIEFING")
    print("-" * 78)
    for line in graph_briefing(engine.retriever.graph):
        print("- " + line)


def main() -> int:
    try:
        get_settings().require()
    except RuntimeError as exc:
        print(exc)
        return 1

    args = sys.argv[1:]
    engine = GraphGroundedRAG()
    print(f"Graph-Grounded RAG demo  |  LangChain text-to-Cypher over Neo4j  |  model: "
          f"{get_settings().llm_model}")

    if args and args[0] == "--briefing":
        run_briefing(engine)
        return 0

    if args and args[0] == "--compare":
        from llm.baseline import VanillaLLM

        vanilla = VanillaLLM()
        for question in HERO_QUESTIONS + [TRAP_QUESTION]:
            show_compare(engine, vanilla, question)
        return 0

    questions = args or HERO_QUESTIONS
    for question in questions:
        show(engine, question)
    print("\n" + "=" * 78)
    print("Try: `python demo.py --compare`  or  `python demo.py --briefing`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
