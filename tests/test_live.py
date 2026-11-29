import pytest
from config import get_settings
from knowledge.graph import Graph
from knowledge.scenario import dependencies, dependency_present, set_dependency

pytestmark = [pytest.mark.live, pytest.mark.skipif(not get_settings().neo4j_uri, reason='Configure demo Neo4j')]


def test_living_knowledge():
    # Run only on the disposable seeded demo; restore the original state.
    with Graph() as graph:
        initial = dependency_present(graph)
        try:
            set_dependency(graph, True)
            before = dependencies(graph)
            set_dependency(graph, False)
            after = dependencies(graph)
            assert len(before['relationships']) == len(after['relationships']) + 1
            assert not dependency_present(graph)
            set_dependency(graph, True)
            assert len(dependencies(graph)['relationships']) == len(before['relationships'])
        finally:
            set_dependency(graph, initial)
