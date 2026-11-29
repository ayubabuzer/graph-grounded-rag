"""Deterministic graph briefing.

Runs a small set of fixed, known-good Cypher queries to summarise the graph. This
is a reliable opener for a demo: it never depends on LLM-generated Cypher, so it
cannot return "I don't know".

The label-count query is schema-agnostic; the risk/single-source insights assume
the supply-chain schema and are skipped gracefully on a different graph.
"""
from __future__ import annotations


def _safe(graph, cypher: str) -> list[dict]:
    try:
        return graph.query(cypher)
    except Exception:
        return []


def graph_briefing(graph) -> list[str]:
    """Return a list of human-readable insight lines about the graph."""
    lines: list[str] = []

    counts = _safe(graph, "MATCH (n) UNWIND labels(n) AS label "
                          "RETURN label, count(*) AS n ORDER BY n DESC")
    if counts:
        lines.append("Graph contents: "
                     + ", ".join(f"{r['n']} {r['label']}" for r in counts))

    rels = _safe(graph, "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n "
                        "ORDER BY n DESC")
    if rels:
        lines.append("Relationships: "
                     + ", ".join(f"{r['n']} {r['t']}" for r in rels))

    high_risk = _safe(graph, "MATCH (s:Supplier)-[:HAS_CONTRACT]->(c:Contract) "
                             "WHERE toLower(c.risk) = 'high' "
                             "RETURN s.name AS name ORDER BY name")
    if high_risk:
        lines.append("Suppliers on high-risk contracts: "
                     + ", ".join(r["name"] for r in high_risk))

    spof = _safe(graph, "MATCH (c:Component)<-[:PRODUCES]-(s:Supplier) "
                        "WITH c, count(DISTINCT s) AS suppliers "
                        "WHERE suppliers = 1 "
                        "MATCH (c)<-[:PRODUCES]-(s:Supplier) "
                        "RETURN c.name AS component, s.name AS sole_supplier "
                        "ORDER BY component")
    if spof:
        lines.append("Components with one recorded producer (potential single-source risk): "
                     + ", ".join(f"{r['component']} (only {r['sole_supplier']})"
                                 for r in spof))

    return lines
