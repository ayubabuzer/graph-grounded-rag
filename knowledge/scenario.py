"""One intentionally narrow, reversible supply-chain demonstration."""
from knowledge.retrieval import pack_records

QUESTION = 'Which suppliers directly depend on Andes Copper Mining?'
PARAMS = {'source': 'S2', 'target': 'S6', 'name': 'sources_copper_from'}


def dependencies(graph):
    return pack_records(graph.query('MATCH p=(s:Supplier)-[:DEPENDS_ON]->(u:Supplier {id:$target}) RETURN p ORDER BY s.id', PARAMS))


def set_dependency(graph, present):
    # Only the known sample edge, with the original source property.
    if present:
        query = 'MATCH (s:Supplier {id:$source}), (u:Supplier {id:$target}) MERGE (s)-[r:DEPENDS_ON]->(u) SET r.relationship=$name RETURN count(r) AS changed'
    else:
        query = 'MATCH (s:Supplier {id:$source})-[r:DEPENDS_ON]->(u:Supplier {id:$target}) DELETE r RETURN count(*) AS changed'
    return graph.query(query, PARAMS)[0]['changed']


def dependency_present(graph):
    return bool(graph.query('MATCH (:Supplier {id:$source})-[r:DEPENDS_ON]->(:Supplier {id:$target}) RETURN count(r) AS total', PARAMS)[0]['total'])
