"""Deterministic schema and graph summaries, independent of the LLM."""


def describe(graph):
    return {
        'entities': graph.query('MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS total, collect(DISTINCT keys(n)) AS property_sets ORDER BY label'),
        'patterns': graph.query('MATCH (a)-[r]->(b) RETURN labels(a) AS source, type(r) AS relationship, labels(b) AS target, count(*) AS total, collect(DISTINCT keys(r)) AS property_sets ORDER BY relationship'),
        'definitions': graph.query('MATCH (t:BusinessTerm) RETURN properties(t) AS term ORDER BY t.name'),
    }


def briefing(graph):
    from knowledge.retrieval import pack_records
    rows = graph.query('MATCH p=()-[]->() RETURN p LIMIT 101')
    return {'schema': describe(graph),
            'totals': graph.query('MATCH (n) RETURN count(n) AS nodes')[0] | graph.query('MATCH ()-[r]->() RETURN count(r) AS relationships')[0],
            'sample': pack_records(rows[:100], len(rows)>100)}
