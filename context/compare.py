"""Same answer model; independent context providers; transparent errors/metrics."""
from __future__ import annotations
import time
from dataclasses import asdict
from config import get_settings
from context.common import context_tokens
from context.providers import CSVContext, SemanticContext, SQLContext
from llm.answer_generator import AnswerGenerator
from retriever.graph_retriever import GraphRetriever


def build_providers():
    return [CSVContext(), SemanticContext(), SQLContext(), GraphRetriever()]


def run_one(provider, generator, question):
    started = time.perf_counter()
    result = {"method": provider.name, "question": question}
    try:
        context = provider.retrieve(question)
        retrieved = time.perf_counter()
        result.update(asdict(context), retrieval_s=retrieved-started)
        answer = generator.generate(question, context.text)
        result.update(answer=answer.answer, values=answer.values, status=answer.status,
                      answer_usage=answer.usage, context_chars=len(context.text),
                      generation_s=time.perf_counter()-retrieved)
        try:
            result["context_tokens"] = context_tokens(context.text, get_settings().llm_model)
        except Exception:
            result["context_tokens"] = None  # never invent token counts
    except Exception as exc:
        result.update(status="error", error=str(exc), values=[])
    result["latency_s"] = time.perf_counter()-started
    return result
