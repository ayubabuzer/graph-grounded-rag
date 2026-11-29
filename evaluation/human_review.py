"""Historical no-context evaluation (not a fair enterprise-context comparison).
Use evaluation.evaluate for the V2 benchmark.

Human-in-the-loop evaluation for Graph-Grounded RAG.

Evaluation is deliberately kept to a single, honest format: an LLM generates a
small, data-grounded question set, every question is answered twice — with the
knowledge graph (Graph-Grounded RAG) and without it (the same model, no graph access) — and
the results are written to ``evaluation/results/human_review.json`` for a human to
score. There is no automatic grader to game.

The generated set is grounded ONLY in the actual data and deliberately mixes:

  - ``single_hop``   : a direct lookup answerable from one relationship.
  - ``multi_hop``    : needs two or more relationships chained together.
  - ``unanswerable`` : plausible supply-chain questions about entities, attributes
                       or relationships that are NOT present in the dataset. A
                       correct system must say "I don't know" rather than fabricate.
                       These let a human check whether each "I don't know" answer
                       is legitimate (i.e. genuinely unsupported by the data).

Run:

    python -m evaluation.human_review --n 30
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from config import ROOT, RESULTS_DIR, get_settings

DATA_DIR = ROOT / "data" / "supplychain"
OUT_FILE = RESULTS_DIR / "human_review.json"

# Order roughly follows the schema: entity tables first, then junction tables.
CSV_FILES = [
    "suppliers.csv", "products.csv", "components.csv", "contracts.csv",
    "customers.csv", "facilities.csv", "business_terms.csv",
    "produces.csv", "part_of.csv", "supplies.csv", "has_contract.csv",
    "sold_to.csv", "depends_on.csv", "operates.csv",
]


def data_summary() -> str:
    """A compact text description of every table — the grounding for generation."""
    blocks: list[str] = []
    for name in CSV_FILES:
        path = DATA_DIR / name
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        columns = ", ".join(rows[0].keys())
        sample = rows[:6]
        sample_lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in sample)
        blocks.append(
            f"# {name}\n"
            f"columns: {columns}\n"
            f"rows ({len(rows)} total, showing {len(sample)}):\n"
            f"{sample_lines}"
        )
    return "\n\n".join(blocks)


def _parse_json(raw: str) -> list[dict]:
    """Tolerant JSON-array extraction from an LLM response."""
    raw = (raw or "").strip()
    if raw.startswith("```"):
        # drop the opening fence (``` or ```json) and the trailing fence
        raw = raw.split("```", 2)[1] if raw.count("```") >= 2 else raw.strip("`")
        if raw.lstrip().startswith("json"):
            raw = raw.lstrip()[4:]
    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end + 1]
    return json.loads(raw)


_GEN_SYSTEM = (
    "You generate evaluation questions for a question-answering system that runs "
    "over a supply-chain knowledge graph. Use ONLY the dataset you are given. "
    "Return strict JSON and nothing else."
)


def generate_questions(llm, n: int) -> list[dict]:
    """Ask the LLM for a grounded, category-balanced question set."""
    summary = data_summary()
    n_unanswerable = max(1, round(n * 0.2))
    n_multi = round((n - n_unanswerable) * 0.5)
    n_single = n - n_unanswerable - n_multi

    prompt = f"""You are building a benchmark for a system that answers questions over a
supply-chain knowledge graph built from the tables below.

DATASET (the ONLY source of truth — every fact must come from here):
{summary}

Generate EXACTLY {n} questions as a JSON array. Each element must be an object:
{{"question": str, "category": "single_hop" | "multi_hop" | "unanswerable", "expectation": str}}

Composition:
- {n_single} with category "single_hop": answerable from ONE relationship or table
  (e.g. "Which country is supplier <name> based in?"). Use real names/ids from the data.
- {n_multi} with category "multi_hop": require chaining 2+ relationships across tables
  (e.g. "Which customers would be exposed if a supplier in China were disrupted?").
  Use real names/ids from the data.
- {n_unanswerable} with category "unanswerable": plausible, realistic supply-chain
  questions about entities, attributes, or relationships that are NOT present in this
  dataset, so the correct response is to refuse / say "I don't know". Do NOT make them
  obviously silly — they must look like genuine questions a user might ask.

"expectation": one short sentence. For answerable questions, state the correct answer.
For "unanswerable", state which fact is missing from the data, so a reviewer can confirm
that "I don't know" is the legitimate response.

Return ONLY the JSON array, no prose, no code fences."""

    response = llm.invoke(
        [{"role": "system", "content": _GEN_SYSTEM},
         {"role": "user", "content": prompt}]
    )
    return _parse_json(response.content or "")


def run(n: int) -> dict:
    settings = get_settings().require()

    from langchain_openai import ChatOpenAI
    from llm.baseline import VanillaLLM
    from llm.graph_grounded_rag import GraphGroundedRAG

    # A little temperature for variety in the generated questions; the answering
    # models stay deterministic (temperature=0) inside GraphGroundedRAG / VanillaLLM.
    gen_llm = ChatOpenAI(
        model=settings.llm_model, temperature=0.4, api_key=settings.openai_api_key
    )

    print(f"Generating {n} data-grounded questions ...")
    questions = generate_questions(gen_llm, n)
    print(f"Got {len(questions)} questions. Answering each with and without the graph ...\n")

    engine = GraphGroundedRAG()
    vanilla = VanillaLLM()

    items: list[dict] = []
    for i, q in enumerate(questions, 1):
        question = (q.get("question") or "").strip()
        if not question:
            continue
        category = q.get("category", "")
        print(f"[{i}/{len(questions)}] {category:<12} {question}")

        # An invalid generated Cypher must not crash the whole run.
        try:
            gr = engine.answer(question)
            graph_answer, cypher, grounded = gr.answer, gr.cypher, gr.grounded
        except Exception as exc:
            graph_answer, cypher, grounded = f"[error: {exc}]", "", False
        try:
            plain_answer = vanilla.answer(question)
        except Exception as exc:
            plain_answer = f"[error: {exc}]"

        items.append({
            "id": i,
            "category": category,
            "question": question,
            "expectation": q.get("expectation", ""),
            "graph_grounded_rag_answer": graph_answer,
            "graph_grounded_rag_cypher": cypher,
            "graph_grounded_rag_grounded": grounded,
            "plain_llm_answer": plain_answer,
            "your_verdict": "",   # fill in: correct | incorrect | partial
            "notes": "",
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"count": len(items), "out": str(OUT_FILE)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a data-grounded question set and answer it with vs "
                    "without the graph, for a human to judge."
    )
    parser.add_argument(
        "--n", type=int, default=30,
        help="Number of questions to generate (default: 30).",
    )
    args = parser.parse_args()

    try:
        result = run(args.n)
    except RuntimeError as exc:
        print(exc)
        return 1

    print(
        f"\nWrote {result['count']} reviewed items to {result['out']}.\n"
        "Open it and fill in 'your_verdict' (correct | incorrect | partial) for each."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
