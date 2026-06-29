"""Natural-language -> Cypher retrieval using LangChain over Neo4j.

This is a thin wrapper around LangChain's `GraphCypherQAChain`. Given a question
it:

  1. reads the live Neo4j schema,
  2. lets the LLM write a Cypher query for the question (text-to-Cypher),
  3. executes that Cypher against Neo4j, and
  4. returns the generated Cypher together with the rows it produced.

Because the Cypher is generated from the schema, the retriever is fully generic:
point it at any Neo4j graph and it works with no domain-specific code.
"""
from __future__ import annotations

from dataclasses import dataclass

from config import Settings, get_settings

# Generic, schema-agnostic guidance for translating questions into Cypher.
# It hardcodes no labels or values — only reusable best practices — so it works
# on any graph.
CYPHER_GENERATION_TEMPLATE = """You are an expert Neo4j engineer translating a user question into a Cypher query.

Use ONLY the node labels, relationship types and properties in the schema below.
Do not invent labels, relationships or properties that are not in the schema.

Schema:
{schema}

Guidelines:
- Follow the relationship directions exactly as shown in the schema.
- For string property filters, match case-insensitively and partially, because the
  user's wording may not exactly equal the stored value. Prefer
  `WHERE toLower(n.prop) CONTAINS toLower('value')` over `n.prop = 'value'`.
- If the question asks for the definition or meaning of a term, find the node whose
  name/title matches that term and return its definition/description text property,
  rather than computing anything from the data.
- A question about what is "affected/impacted if X fails" means everything that
  DEPENDS ON X's outputs. Collect ALL paths from X to the target (e.g. both a direct
  output edge and any indirect path through intermediate nodes), typically with a
  UNION, and return the distinct results.
- Return human-readable properties (names, titles, descriptions), not whole nodes.
- Output ONLY the Cypher query: no explanations, comments or markdown fences.

Examples (adapt the pattern to the schema and question; these illustrate style):

# Multi-hop join across several relationships
Question: Which customers are exposed to high-risk suppliers?
Cypher: MATCH (k:Customer)<-[:SOLD_TO]-(p:Product)<-[:PART_OF]-(:Component)<-[:PRODUCES]-(s:Supplier)-[:HAS_CONTRACT]->(ct:Contract)
WHERE toLower(ct.risk) = toLower('high')
RETURN DISTINCT k.name AS customer, p.name AS product, s.name AS supplier

# "Affected if X fails" — union of every path from X to the target
Question: Which products are affected if Rhine Electronics fails?
Cypher: MATCH (s:Supplier) WHERE toLower(s.name) CONTAINS toLower('Rhine Electronics')
CALL {{ WITH s MATCH (s)-[:SUPPLIES]->(p:Product) RETURN p
        UNION
        WITH s MATCH (s)-[:PRODUCES]->(:Component)-[:PART_OF]->(p:Product) RETURN p }}
RETURN DISTINCT p.name AS product

# Definition / glossary lookup
Question: What is Customer Exposure?
Cypher: MATCH (t:BusinessTerm) WHERE toLower(t.name) CONTAINS toLower('Customer Exposure')
RETURN t.definition AS definition

Question: {question}
Cypher query:"""


@dataclass
class RetrievalResult:
    question: str
    cypher: str
    rows: list[dict]
    answer: str

    @property
    def is_empty(self) -> bool:
        return not self.rows


def build_graph(settings: Settings | None = None):
    """Connect to Neo4j via LangChain's Neo4jGraph wrapper.

    `enhanced_schema=True` makes the schema string include example property values,
    so the LLM can match real stored values (e.g. the full supplier name) instead of
    guessing — a generic improvement that needs no per-domain code.
    """
    from langchain_neo4j import Neo4jGraph

    s = (settings or get_settings()).require()
    return Neo4jGraph(
        url=s.neo4j_uri,
        username=s.neo4j_user,
        password=s.neo4j_password,
        enhanced_schema=True,
    )


class GraphRetriever:
    def __init__(self, graph=None, llm=None, top_k: int = 50):
        from langchain_core.prompts import PromptTemplate
        from langchain_neo4j import GraphCypherQAChain
        from langchain_openai import ChatOpenAI

        s = get_settings().require()
        self.graph = graph or build_graph(s)
        self.llm = llm or ChatOpenAI(
            model=s.llm_model, temperature=0, api_key=s.openai_api_key
        )
        cypher_prompt = PromptTemplate(
            input_variables=["schema", "question"],
            template=CYPHER_GENERATION_TEMPLATE,
        )
        # SECURITY REVIEW REQUIRED — AI-generated change to security-critical code.
        # The LLM generates Cypher that runs against the database; use a read-only
        # Neo4j user/role in production to bound the blast radius (see README).
        self.chain = GraphCypherQAChain.from_llm(
            self.llm,
            graph=self.graph,
            cypher_prompt=cypher_prompt,
            allow_dangerous_requests=True,
            return_intermediate_steps=True,
            top_k=top_k,
        )

    @property
    def schema(self) -> str:
        return self.graph.schema

    def retrieve(self, question: str) -> RetrievalResult:
        result = self.chain.invoke({"query": question})
        cypher, rows = _parse_intermediate_steps(result.get("intermediate_steps", []))
        return RetrievalResult(
            question=question,
            cypher=cypher,
            rows=rows,
            answer=(result.get("result") or "").strip(),
        )


def _parse_intermediate_steps(steps) -> tuple[str, list[dict]]:
    """Pull the generated Cypher and the returned rows out of the chain output."""
    cypher, rows = "", []
    for step in steps or []:
        if not isinstance(step, dict):
            continue
        if step.get("query"):
            cypher = str(step["query"]).strip()
        context = step.get("context")
        if isinstance(context, list):
            rows = context
    return cypher, rows
