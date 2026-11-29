"""Translate the structured CSV dataset into a Neo4j knowledge graph.

This is the project's ETL step: tabular rows become graph nodes and relationships.
Entity tables (suppliers.csv, products.csv, ...) become nodes; junction tables
(produces.csv, sold_to.csv, ...) become relationships. The mapping is declarative
(NODES and RELATIONSHIPS below), so adding a column or a new table is a one-line
change.

All data is written with parameterised Cypher (`UNWIND $rows ...`); CSV values are
never string-interpolated into the query, so the loader is injection-safe. Only
the schema identifiers (labels / relationship types), which come from this file
and not from the data, are formatted into the statements.

    python -m ingestion.generate_graph
"""
from __future__ import annotations

import csv
import sys

from config import ROOT, get_settings

DATA_DIR = ROOT / "data" / "supplychain"
SCHEMA_FILE = ROOT / "graph" / "schema.cypher"

# Node tables: (csv file, node label, key column, columns to cast to int)
NODES = [
    ("suppliers.csv", "Supplier", "id", {"tier"}),
    ("products.csv", "Product", "id", set()),
    ("components.csv", "Component", "id", set()),
    ("contracts.csv", "Contract", "id", {"value"}),
    ("customers.csv", "Customer", "id", set()),
    ("facilities.csv", "Facility", "id", set()),
    ("business_terms.csv", "BusinessTerm", "name", set()),
]

# Relationship tables:
# (csv file, start label, start column, REL type, end label, end column, int columns)
RELATIONSHIPS = [
    ("produces.csv", "Supplier", "supplier_id", "PRODUCES", "Component", "component_id", set()),
    ("part_of.csv", "Component", "component_id", "PART_OF", "Product", "product_id", {"quantity"}),
    ("supplies.csv", "Supplier", "supplier_id", "SUPPLIES", "Product", "product_id", set()),
    ("has_contract.csv", "Supplier", "supplier_id", "HAS_CONTRACT", "Contract", "contract_id", set()),
    ("sold_to.csv", "Product", "product_id", "SOLD_TO", "Customer", "customer_id", {"annual_units"}),
    ("depends_on.csv", "Supplier", "supplier_id", "DEPENDS_ON", "Supplier", "depends_on_id", set()),
    ("operates.csv", "Supplier", "supplier_id", "OPERATES", "Facility", "facility_id", set()),
]


def _read(filename: str, int_cols: set[str]) -> list[dict]:
    with (DATA_DIR / filename).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for col in int_cols:
            if row.get(col):
                row[col] = int(row[col])
    return rows


def _key_column(label: str) -> str:
    return "name" if label == "BusinessTerm" else "id"


def _apply_schema(graph) -> None:
    """Run the constraint/index statements in graph/schema.cypher."""
    for block in SCHEMA_FILE.read_text().split(";"):
        lines = [ln for ln in block.splitlines() if not ln.strip().startswith("//")]
        stmt = "\n".join(lines).strip()
        if stmt:
            graph.query(stmt)


def _load_nodes(graph, filename, label, key, int_cols) -> int:
    rows = _read(filename, int_cols)
    graph.query(
        f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.{key}}}) SET n += row",
        {"rows": rows},
    )
    return len(rows)


def _load_relationships(graph, filename, a_label, a_col, rel, b_label, b_col, int_cols) -> int:
    raw = _read(filename, int_cols)
    rows = [
        {"a": r[a_col], "b": r[b_col],
         "props": {k: v for k, v in r.items() if k not in (a_col, b_col)}}
        for r in raw
    ]
    a_key, b_key = _key_column(a_label), _key_column(b_label)
    result = graph.query(
        f"UNWIND $rows AS row "
        f"MATCH (a:{a_label} {{{a_key}: row.a}}), (b:{b_label} {{{b_key}: row.b}}) "
        f"MERGE (a)-[r:{rel}]->(b) SET r += row.props RETURN count(*) AS matched",
        {"rows": rows},
    )
    matched = result[0]["matched"] if result else 0
    if matched != len(rows):
        raise ValueError(f"{filename}: matched {matched} of {len(rows)} relationships")
    return matched


def main() -> int:
    try:
        settings = get_settings().require()
    except RuntimeError as exc:
        print(exc)
        return 1

    from langchain_neo4j import Neo4jGraph

    graph = Neo4jGraph(
        url=settings.neo4j_uri,
        username=settings.neo4j_user,
        password=settings.neo4j_password,
    )

    print("1/3  Applying schema (constraints + indexes) ...")
    _apply_schema(graph)

    print("2/3  Translating CSV entity tables -> nodes ...")
    for filename, label, key, int_cols in NODES:
        n = _load_nodes(graph, filename, label, key, int_cols)
        print(f"       {label:<13} {n:>3} nodes   ({filename})")

    print("3/3  Translating CSV junction tables -> relationships ...")
    for spec in RELATIONSHIPS:
        n = _load_relationships(graph, *spec)
        print(f"       {spec[3]:<13} {n:>3} edges   ({spec[0]})")

    graph.refresh_schema()
    print("\nDone. CSV dataset translated into the Neo4j knowledge graph.\n")
    print(graph.schema)
    return 0


if __name__ == "__main__":
    sys.exit(main())
