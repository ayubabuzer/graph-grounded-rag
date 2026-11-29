"""Compatibility entry point for the original demo, now with explicit context."""
from __future__ import annotations
import time
from dataclasses import asdict, dataclass
from context.common import Context
from llm.answer_generator import AnswerGenerator
from retriever.graph_retriever import GraphRetriever


@dataclass
class GraphGroundedRAGResponse:
    question: str
    answer: str
    cypher: str
    facts: list[dict]
    context: str
    evidence: list[dict]
    values: list[str]
    status: str
    latency_s: float

    @property
    def grounded(self) -> bool:
        """Legacy compatibility only: answered with context, not verified truth."""
        return self.status == "answered" and bool(self.facts)

    @property
    def provenance(self) -> list[str]:
        return sorted({str(e[k]) for e in self.evidence for k in ("source", "target")})

    def to_dict(self) -> dict:
        return asdict(self)


class GraphGroundedRAG:
    def __init__(self, retriever=None, generator=None):
        self.retriever = retriever if retriever is not None else GraphRetriever()
        self.generator = generator if generator is not None else AnswerGenerator()

    def answer(self, question: str) -> GraphGroundedRAGResponse:
        start = time.perf_counter()
        context = self.retriever.retrieve(question)
        answer = self.generator.generate(question, context.text)
        return GraphGroundedRAGResponse(question, answer.answer, context.query,
            context.rows, context.text, context.evidence, answer.values, answer.status,
            time.perf_counter() - start)
