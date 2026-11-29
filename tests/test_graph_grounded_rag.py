"""Live smoke tests for the Graph-Grounded RAG pipeline.

These require a running, seeded Neo4j and an OPENAI_API_KEY. They auto-skip when
those are not configured, so the suite stays green in any environment.

    python -m pytest -q          # or:  python tests/test_graph_grounded_rag.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not get_settings().configured,
        reason="Neo4j and OpenAI credentials required.",
    ),
]


def _mentions(answer: str, names: list[str]) -> bool:
    return all(n.lower() in answer.lower() for n in names)


def test_graph_grounded_rag_answers_a_known_question():
    from llm.graph_grounded_rag import GraphGroundedRAG

    rag = GraphGroundedRAG()

    try:
        resp = rag.answer("Which suppliers are based in China?")

        assert _mentions(
            resp.answer,
            ["Asia Components Co", "Shenzhen Microchips Inc"]
        ), (
            f"Cypher: {resp.cypher}\n"
            f"Context: {resp.context}\n"
            f"Answer: {resp.answer}"
        )
    finally:
        rag.retriever.close()


def test_graph_grounded_rag_returns_generated_cypher_and_rows():
    from llm.graph_grounded_rag import GraphGroundedRAG

    resp = GraphGroundedRAG().answer("Which suppliers have high-risk contracts?")
    assert resp.cypher, "expected a generated Cypher query"
    assert isinstance(resp.facts, list)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
