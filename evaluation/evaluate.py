"""Fixed question set, same answer model, actual results only.
Run: uv run python -m evaluation.evaluate
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean
from config import ROOT, RESULTS_DIR, get_settings
from context.compare import build_providers, run_one
from llm.answer_generator import AnswerGenerator

BENCHMARK = ROOT / "evaluation" / "benchmark.json"


def normalize(value):
    return " ".join(str(value).casefold().split())


def score(result, case):
    expected = {normalize(v) for v in case["expected_values"]}
    actual = {normalize(v) for v in result.get("values", [])}
    status_ok = result.get("status") == case.get("expected_status", "answered")
    if result.get("status") == "error":
        return {"exact": 0, "precision": 0, "recall": 0, "f1": 0}
    overlap = len(expected & actual)
    precision = overlap / len(actual) if actual else float(not expected)
    recall = overlap / len(expected) if expected else float(not actual)
    if not status_ok:
        precision = recall = 0
    return {"exact": int(status_ok and expected == actual), "precision": precision,
            "recall": recall, "f1": 2*precision*recall/(precision+recall) if precision+recall else 0}


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        groups[(row["method"], "all")].append(row)
        groups[(row["method"], row["category"])].append(row)
    output = []
    for (method, category), rows in groups.items():
        tokens = [r["context_tokens"] for r in rows if r.get("context_tokens") is not None]
        output.append(dict(method=method, category=category, n=len(rows),
            accuracy=mean(r["exact"] for r in rows), recall=mean(r["recall"] for r in rows),
            f1=mean(r["f1"] for r in rows), errors=sum(r["status"] == "error" for r in rows),
            mean_context_tokens=mean(tokens) if tokens else None,
            mean_latency_s=mean(r["latency_s"] for r in rows)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Run first N questions for a smoke test")
    parser.add_argument("--output", default=str(RESULTS_DIR / "benchmark_run.json"))
    args = parser.parse_args()
    from pathlib import Path
    cases = json.loads(BENCHMARK.read_text())[:args.limit]
    generator = AnswerGenerator()
    providers = build_providers()
    results = []
    try:
        for case in cases:
            for provider in providers:
                row = run_one(provider, generator, case["question"])
                row.update(id=case["id"], category=case["category"], expected_values=case["expected_values"], **score(row, case))
                results.append(row)
                print(case["id"], provider.name, row["status"], row["exact"], flush=True)
    finally:
        for provider in providers:
            if hasattr(provider, "close"):
                provider.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(model=get_settings().llm_model,
        embedding_model="text-embedding-3-small", semantic_top_k=12,
        timestamp=datetime.now(timezone.utc).isoformat(), results=results,
        summary=summarize(results)), indent=2, default=str))
    print(f"Saved {len(results)} actual observations to {output}")

if __name__ == "__main__":
    main()
