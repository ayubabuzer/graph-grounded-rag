"""No-graph baseline — the SAME LLM as Graph-Grounded RAG, without graph access.

This is the control in the demo's "compare" mode and the Streamlit compare view.
Using the identical model on both sides makes the comparison fair: any difference
is due to the knowledge graph, not a difference in model strength.
"""
from __future__ import annotations

from config import get_settings


class VanillaLLM:
    def __init__(self, llm=None):
        from langchain_openai import ChatOpenAI

        s = get_settings().require()
        # Same model as Graph-Grounded RAG; the only difference is graph access. The label
        # reflects that so the comparison reads as a fair, controlled A/B.
        self.name = f"{s.llm_model} (no graph)"
        self.llm = llm or ChatOpenAI(
            model=s.llm_model, temperature=0, api_key=s.openai_api_key
        )

    def answer(self, question: str) -> str:
        prompt = (
            "Answer this question about a private enterprise supply chain. "
            "You have no database access; answer as best you can.\n\n"
            f"Question: {question}"
        )
        return self.llm.invoke(prompt).content or ""
