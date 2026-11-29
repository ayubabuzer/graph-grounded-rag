from types import SimpleNamespace
import pytest
from knowledge.graph import validate_read
from knowledge.retrieval import pack_records, ask
from knowledge.scenario import set_dependency


class Node(dict):
    def __init__(self, id, name):
        super().__init__(name=name)
        self.element_id, self.labels = id, {'Supplier'}


class Edge(dict):
    def __init__(self, a, b):
        super().__init__(relationship='sources_copper_from')
        self.element_id, self.start_node, self.end_node, self.type = 'r1', a, b, 'DEPENDS_ON'


def test_native_evidence():
    a, b = Node('a','Asia Components Co'), Node('b','Andes Copper Mining')
    edge = Edge(a,b)
    path = SimpleNamespace(nodes=[a,b], relationships=[edge])
    result = pack_records([{'p':path}, {'p':path}])
    assert len(result['nodes']) == 2
    assert len(result['relationships']) == 1
    assert result['relationships'][0]['source'] == 'a'
    assert result['relationships'][0]['target'] == 'b'


def test_no_invented_graph_edges():
    result = pack_records([{'name':'China','evidence':[{'source':'fake','target':'fake'}]}])
    assert result['relationships'] == []
    assert result['nodes'] == []


@pytest.mark.parametrize('query', ['MATCH (n) DELETE n', 'CALL db.labels()', 'MATCH (n) RETURN n; MATCH (n) RETURN n', 'MATCH (n) SET n.x=1 RETURN n'])
def test_reject_writes(query):
    with pytest.raises(ValueError):
        validate_read(query)


def test_read_query():
    assert validate_read('MATCH (n) RETURN n;') == 'MATCH (n) RETURN n'


def test_context_includes_filter_property():
    class Graph:
        def query(self, q): return []
        def retrieve(self, q): return [{'supplier':'Asia Components Co','country':'China'}], False
    class Assistant:
        def complete(self, instruction, data): return 'MATCH (s:Supplier) RETURN s.name AS supplier, s.country AS country'
        def explain(self, question, context):
            assert 'China' in context and 'Asia Components Co' in context
            return 'Asia Components Co'
    assert ask(Graph(), Assistant(), 'Which suppliers are based in China?')['answer'] == 'Asia Components Co'


def test_scenario_uses_fixed_ids():
    class Graph:
        def query(self, q, params):
            assert params['source'] == 'S2' and params['target'] == 'S6'
            assert 'DELETE r' in q
            return [{'changed':1}]
    assert set_dependency(Graph(), False) == 1
