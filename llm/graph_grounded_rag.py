"""The Graph-Grounded RAG engine: LangChain text-to-Cypher over Neo4j -> grounded answer.

This is the public entry point used by the Streamlit app and the demo. `answer()`
returns not just the text but the generated Cypher and the rows it returned, so
every response stays auditable and explainable.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from retriever.graph_retriever import GraphRetriever


@dataclass
class GraphGroundedRAGResponse:
    question: str
    answer: str
    cypher: str
    facts: list[dict]
    provenance: list[str]
    grounded: bool
    latency_s: float

    def to_dict(self) -> dict:
        return asdict(self)


class GraphGroundedRAG:
    def __init__(self, retriever: GraphRetriever | None = None):
        self.retriever = retriever or GraphRetriever()

    def answer(self, question: str) -> GraphGroundedRAGResponse:
        start = time.perf_counter()
        retrieval = self.retriever.retrieve(question)
        latency = time.perf_counter() - start
        return GraphGroundedRAGResponse(
            question=question,
            answer=retrieval.answer,
            cypher=retrieval.cypher,
            facts=retrieval.rows,
            provenance=_entities_from_rows(retrieval.rows),
            grounded=not retrieval.is_empty,
            latency_s=latency,
        )


def _entities_from_rows(rows: list[dict]) -> list[str]:
    out: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        for value in row.values():
            if isinstance(value, str):
                out.add(value)
            elif isinstance(value, (list, tuple)):
                out.update(str(x) for x in value)
    return sorted(out)
