"""Terminal demonstration. Use --compare for all four context strategies."""
from __future__ import annotations
import argparse
from context.compare import build_providers, run_one
from llm.answer_generator import AnswerGenerator
from retriever.graph_retriever import GraphRetriever

HERO_QUESTIONS = [
    "Which upstream suppliers are directly depended on by both Global Metals Ltd and Asia Components Co?",
    "Which customers are potentially exposed to Andes Copper Mining through its own outputs or suppliers that depend on it within four supplier hops? Include direct supply and component paths.",
    "Which suppliers meet our glossary definition of Critical Supplier, and why?",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare", action="store_true")
    group.add_argument("--briefing", action="store_true")
    args = parser.parse_args()
    if args.briefing:
        from llm.briefing import graph_briefing
        provider = GraphRetriever()
        try:
            print("\n".join(graph_briefing(provider.graph)))
        finally:
            provider.close()
        return
    questions = [" ".join(args.question)] if args.question else HERO_QUESTIONS
    generator = AnswerGenerator()
    providers = build_providers() if args.compare else [GraphRetriever()]
    try:
        for question in questions:
            print(f"\nQ: {question}")
            for provider in providers:
                row = run_one(provider, generator, question)
                print(f"\n{provider.name} | {row['status']}")
                print(row.get("answer", row.get("error", "")))
                if row.get("query"): print("Query:", row["query"])
                if row.get("text"): print("Context:\n", row["text"])
                print("Context tokens:", row.get("context_tokens"), "Latency:", round(row["latency_s"], 2))
    finally:
        for provider in providers:
            if hasattr(provider, "close"): provider.close()

if __name__ == "__main__":
    main()
