"""Small shared context contract. No model or database dependencies here."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from config import ROOT

DATA_DIR = ROOT / "data" / "supplychain"


def load_tables(directory: Path = DATA_DIR) -> dict[str, list[dict]]:
    tables = {}
    for path in sorted(directory.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            tables[path.stem] = list(csv.DictReader(f))
    return tables


def glossary(tables: dict[str, list[dict]]) -> str:
    return json.dumps(sorted(tables["business_terms"], key=lambda row: row["name"]), ensure_ascii=False)


@dataclass
class Context:
    method: str
    text: str
    query: str = ""
    rows: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def make_context(method: str, facts, definitions: str, **kwargs) -> Context:
    # Each method receives the same small glossary. This controls for semantic
    # information access, rather than artificially giving it only to the KG.
    text = ("Enterprise business definitions:\n" + definitions +
            "\n\nRetrieved enterprise records:\n" +
            (facts if isinstance(facts, str) else json.dumps(facts, ensure_ascii=False, default=str)))
    return Context(method, text, **kwargs)


def context_tokens(text: str, model: str) -> int:
    import tiktoken
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    return len(enc.encode(text, disallowed_special=()))
