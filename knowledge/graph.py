"""Neo4j access. Generated queries are read-only; writes belong to the demo loader."""
from contextlib import contextmanager
import re
from config import get_settings

# Conservative guardrail for generated Cypher, not a security sandbox.
FORBIDDEN = re.compile(r'\b(CALL|CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|LOAD|FOREACH|GRANT|DENY|REVOKE|USE|SHOW|TERMINATE|START|STOP)\b', re.I)


def validate_read(query):
    query = query.strip().removesuffix(';').strip()
    if not re.match(r'^(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN)\b', query, re.I) or ';' in query or FORBIDDEN.search(query):
        raise ValueError('Expected a single read-only Cypher query.')
    return query


class Graph:
    def __init__(self, driver=None):
        if driver is None:
            from neo4j import GraphDatabase
            s = get_settings()
            if not all((s.neo4j_uri, s.neo4j_user, s.neo4j_password)):
                raise RuntimeError('Configure Neo4j in .env first.')
            driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
        self.driver = driver

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.driver.close()

    def query(self, cypher, params=None):
        """Trusted, application-owned queries only (also used by ingestion)."""
        from neo4j import Query
        with self.driver.session() as session:
            return [dict(row) for row in session.run(Query(cypher, timeout=15), params or {})]

    def retrieve(self, cypher, limit=200):
        from neo4j import Query, READ_ACCESS
        cypher = validate_read(cypher)
        with self.driver.session(default_access_mode=READ_ACCESS) as session:
            if session.run(Query('EXPLAIN ' + cypher, timeout=10)).consume().query_type != 'r':
                raise ValueError('Generated query is not read-only.')
            result = session.run(Query(cypher, timeout=15))
            rows = []
            for row in result:
                rows.append(dict(row))
                if len(rows) > limit:
                    break
            return rows[:limit], len(rows) > limit

    def snapshot(self, limit=250):
        nodes = self.query('MATCH (n) RETURN n LIMIT $limit', {'limit': limit + 1})
        edges = self.query('MATCH p=()-[]->() RETURN p LIMIT $limit', {'limit': limit + 1})
        from knowledge.retrieval import pack_records
        return pack_records(nodes[:limit] + edges[:limit], len(nodes)>limit or len(edges)>limit)
