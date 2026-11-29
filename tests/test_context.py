"""Offline tests: no Neo4j, API key or external dependencies needed."""
import json
from types import SimpleNamespace
import pytest
from context.common import load_tables, make_context
from context.providers import CSVContext, SQLContext, SemanticContext, semantic_records
from evaluation.evaluate import score, summarize, BENCHMARK
from llm.answer_generator import AnswerGenerator
from llm.graph_grounded_rag import GraphGroundedRAG
from retriever.graph_retriever import split_evidence, CYPHER_GENERATION_TEMPLATE

class FakeLLM:
    def __init__(self, content): self.content = content
    def invoke(self, prompt):
        self.prompt = prompt
        return SimpleNamespace(content=self.content, usage_metadata={})


def test_raw_context_includes_junctions_and_glossary():
    text = CSVContext().retrieve("anything").text
    assert all(x in text for x in ("depends_on.csv", "sold_to.csv", "Critical Supplier", "S2,S6"))


def test_semantic_preserves_all_rows_and_names():
    tables = load_tables()
    chunks = semantic_records(tables)
    assert len(chunks) == sum(len(v) for k,v in tables.items() if k != "business_terms")
    assert any("depends_on" in c and "Andes Copper Mining" in c for c in chunks)


def test_sql_query_and_write_rejection():
    llm = FakeLLM("SELECT name FROM suppliers WHERE country='China' ORDER BY name")
    provider = SQLContext(llm=llm)
    assert [r["name"] for r in provider.retrieve("China").rows] == ["Asia Components Co", "Shenzhen Microchips Inc"]
    llm.content = "DELETE FROM suppliers"
    with pytest.raises(Exception): provider.retrieve("delete")
    provider.close()


def test_sql_recursive_dependency():
    sql = """WITH RECURSIVE d(id,depth) AS (SELECT 'S6',0 UNION SELECT depends_on.supplier_id,d.depth+1 FROM depends_on JOIN d ON depends_on.depends_on_id=d.id WHERE d.depth<4) SELECT DISTINCT suppliers.name FROM d JOIN suppliers ON suppliers.id=d.id"""
    provider = SQLContext(llm=FakeLLM(sql))
    assert {r['name'] for r in provider.retrieve('dependencies').rows} == {'Andes Copper Mining','Global Metals Ltd','Asia Components Co'}
    provider.close()


def test_split_evidence_keeps_actual_edges_only():
    edge = dict(source="A",target="B",relationship="DEPENDS_ON",source_id="1",target_id="2",edge_id="3")
    facts, edges = split_evidence([{"supplier":"A","evidence":[edge]}, {"supplier":"A","evidence":[edge]}])
    assert len(edges)==1 and facts[0]=={"supplier":"A"}
    assert edges[0]["edge_id"]=="3"


def test_prompt_template_formats():
    prompt = CYPHER_GENERATION_TEMPLATE.format(schema="schema",definitions="defs",question="question")
    assert "source: startNode" in prompt and "question" in prompt


def test_shared_answer_uses_exact_context():
    llm = FakeLLM('{"answer":"A", "values":["A"], "status":"answered"}')
    generator = AnswerGenerator(llm)
    response = generator.generate("Q", "EXACT CONTEXT")
    assert response.values == ["A"] and "EXACT CONTEXT" in llm.prompt[1][1]


def test_response_abstention_is_not_grounded():
    class Retriever:
        def retrieve(self, question): return make_context("KG", [], "[]", query="RETURN 1")
    generator = AnswerGenerator(FakeLLM('{"answer":"Unknown", "values":[], "status":"insufficient_context"}'))
    result = GraphGroundedRAG(Retriever(),generator).answer("Q")
    assert not result.grounded and result.status == "insufficient_context"


def test_scoring_penalizes_missing_and_extra_values():
    case = {"expected_values":["A","B"]}
    assert score({"values":["A","C"],"status":"answered"},case)["f1"] == .5
    assert score({"values":[],"status":"error"},{"expected_values":[],"expected_status":"insufficient_context"})["exact"] == 0


def test_benchmark_size_and_critical_supplier_gold():
    cases = json.loads(BENCHMARK.read_text())
    assert len(cases)==20 and len({c['id'] for c in cases})==20
    tables=load_tables()
    high={r['id'] for r in tables['contracts'] if r['risk']=='high'}
    ids={r['supplier_id'] for r in tables['has_contract'] if r['contract_id'] in high}
    expected={r['name'] for r in tables['suppliers'] if r['id'] in ids and r['criticality']=='high'}
    assert set(cases[16]['expected_values']) == expected
