"""Three compact non-graph context providers using the same CSV source."""
from __future__ import annotations
import json
import math
import sqlite3
from context.common import load_tables, glossary, make_context
from llm.answer_generator import make_llm
from config import get_settings


class CSVContext:
    name = "Raw CSV"

    def __init__(self, tables=None):
        self.tables = tables if tables is not None else load_tables()

    def retrieve(self, question):
        import csv
        import io
        blocks = []
        for name, rows in self.tables.items():
            if name == "business_terms" or not rows:
                continue
            out = io.StringIO()
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            blocks.append(f"{name}.csv\n{out.getvalue()}")
        return make_context(self.name, "\n".join(blocks), glossary(self.tables))


def semantic_records(tables):
    """Preserve every source row, including junctions, with readable entity names."""
    names = {row["id"]: row.get("name", row["id"]) for rows in tables.values()
             for row in rows if "id" in row}
    chunks = []
    for name, rows in tables.items():
        if name == "business_terms":
            continue
        for row in rows:
            readable = {k: (f"{v} ({names[v]})" if k.endswith("_id") and v in names else v)
                        for k, v in row.items()}
            chunks.append(name + ": " + json.dumps(readable, ensure_ascii=False))
    return chunks


def cosine(a, b):
    denom = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / denom if denom else 0.0


class SemanticContext:
    name = "Semantic RAG"

    def __init__(self, tables=None, embeddings=None, top_k=12):
        self.tables = tables if tables is not None else load_tables()
        if embeddings is None:
            from langchain_openai import OpenAIEmbeddings
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=get_settings().openai_api_key)
        self.embeddings = embeddings
        self.top_k = top_k
        self.chunks = semantic_records(self.tables)
        self.vectors = None

    def retrieve(self, question):
        if self.vectors is None:
            self.vectors = self.embeddings.embed_documents(self.chunks)
        vector = self.embeddings.embed_query(question)
        ranked = sorted(range(len(self.chunks)), key=lambda i: cosine(vector, self.vectors[i]), reverse=True)
        chunks = [self.chunks[i] for i in ranked[:self.top_k]]
        return make_context(self.name, chunks, glossary(self.tables))


class SQLContext:
    name = "Text-to-SQL"

    def __init__(self, tables=None, llm=None):
        self.tables = tables if tables is not None else load_tables()
        self.llm = llm if llm is not None else make_llm()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        schemas = []
        integers = {"tier", "value", "quantity", "annual_units"}
        for name, rows in self.tables.items():
            if not rows:
                continue
            cols = list(rows[0])
            schema = f'CREATE TABLE "{name}" (' + ", ".join(f'"{c}" ' + ("INTEGER" if c in integers else "TEXT") for c in cols) + ")"
            self.db.execute(schema)
            self.db.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" for _ in cols)})',
                                [[r[c] for c in cols] for r in rows])
            schemas.append(schema)
        self.db.commit()
        self.db.execute("PRAGMA query_only = ON")
        # Restrict generated SQL to SELECT, reads, functions and recursive CTEs.
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        self.db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        self.schema = "\n".join(schemas)

    def close(self):
        self.db.close()

    def retrieve(self, question):
        from retriever.graph_retriever import clean_cypher
        definitions = glossary(self.tables)
        prompt = f"""Generate one read-only SQLite SELECT (WITH RECURSIVE allowed).
Use the schema, exact columns and business definitions. Join using IDs. For supply
exposure consider direct supplies and component paths through produces/part_of,
and upstream depends_on chains (up to four hops) when asked about all dependencies.
Return self-contained evidence supporting the answer.
Include relevant intermediate entity names and properties
used to filter results, not just IDs or final entity names.
The answer-generation LLM cannot see the generated SQL.
Use meaningful column aliases.
Avoid duplicate results and invented properties. If data is unavailable return no rows.
Return SQL only.\nSchema:\n{self.schema}\nDefinitions:\n{definitions}\nQuestion: {question}"""
        message = self.llm.invoke(prompt)
        sql = clean_cypher(message.content)
        import time
        deadline = time.monotonic() + 10
        self.db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            rows = [dict(row) for row in self.db.execute(sql).fetchall()]
        finally:
            self.db.set_progress_handler(None, 0)
        return make_context(self.name, rows, definitions, query=sql, rows=rows,
                            usage=getattr(message, "usage_metadata", None) or {})
