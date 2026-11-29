"""Four experiences, one enterprise knowledge graph."""
import streamlit as st
import streamlit.components.v1 as components
from config import get_settings
from knowledge.graph import Graph
from knowledge.insights import briefing, describe
from knowledge.retrieval import ask, as_json
from knowledge.scenario import QUESTION, dependencies, dependency_present, set_dependency
from knowledge.visualization import graph_html
from llm.assistant import Assistant


def render(evidence):
    if evidence['nodes']:
        components.html(graph_html(evidence), height=540)
    else:
        st.caption('No native graph entities returned for this result.')
    if evidence.get('truncated'):
        st.caption('Bounded sample or truncated results; not a complete graph.')


def overview(graph):
    st.header('Understand the business')
    st.caption('A briefing from the current graph, not a static company description.')
    data = briefing(graph)
    a,b = st.columns(2)
    a.metric('Business objects', data['totals']['nodes'])
    b.metric('Relationships', data['totals']['relationships'])
    st.dataframe(data['schema']['entities'], hide_index=True)
    if st.button('Generate AI briefing', type='primary'):
        with st.spinner('Preparing a business briefing…'):
            st.session_state['briefing'] = Assistant().explain('Introduce this modelled business to a new colleague. Explain how objects connect, notable recorded patterns and limitations of the sample.', as_json(data))
    if 'briefing' in st.session_state:
        st.markdown(st.session_state['briefing'])
    with st.expander('Business definitions'):
        st.json(data['schema']['definitions'])
    with st.expander('Relationship patterns'):
        st.dataframe(data['schema']['patterns'], hide_index=True)


def explorer(graph):
    st.header('Explore connected knowledge')
    st.caption('Inspect the graph directly. No LLM required.')
    snapshot = graph.snapshot()
    labels = sorted({l for n in snapshot['nodes'] for l in n['labels']})
    selected = st.multiselect('Business object types', labels, default=labels)
    ids = {n['id'] for n in snapshot['nodes'] if set(n['labels']) & set(selected)}
    nodes = [n for n in snapshot['nodes'] if n['id'] in ids]
    edges = [r for r in snapshot['relationships'] if r['source'] in ids and r['target'] in ids]
    render({'nodes': nodes, 'relationships': edges, 'truncated': snapshot['truncated']})
    if nodes:
        choices = {n['id']: n for n in nodes}
        chosen = st.selectbox('Inspect an object', list(choices), format_func=lambda i: str(choices[i]['properties'].get('name') or choices[i]['properties'].get('id') or i))
        st.json(choices[chosen])
        st.json([r for r in edges if chosen in (r['source'], r['target'])])


def questions(graph):
    st.header('Ask the enterprise')
    st.caption('Natural language → Cypher → retrieved evidence → AI explanation.')
    presets = [QUESTION, 'Which customers buy products containing components produced by Asia Components Co? Explain the paths.', 'Which suppliers meet our definition of Critical Supplier?', 'Which suppliers are based in China?', 'Custom question']
    preset = st.selectbox('Example question', presets)
    question = st.text_area('Question', '' if preset == 'Custom question' else preset, key='question_'+str(presets.index(preset)))
    if st.button('Ask', type='primary', disabled=not question.strip()):
        with st.spinner('Retrieving enterprise knowledge…'):
            st.session_state['answer'] = ask(graph, Assistant(), question)
    result = st.session_state.get('answer')
    if result:
        st.caption(result['question'])
        st.markdown(result['answer'])
        render(result)
        st.caption('Only nodes and edges returned by the executed query. Evidence does not independently verify every AI claim.')
        with st.expander('Generated Cypher and exact context'):
            st.code(result['query'], language='text')
            st.code(result['context'], language='json')


def living(graph):
    st.header('Living knowledge')
    st.warning('Disposable supply-chain demo only. These controls change the actual Neo4j sample relationship.')
    st.write(QUESTION)
    before = dependencies(graph)
    st.metric('Recorded direct dependencies', len(before['relationships']))
    render(before)
    active = dependency_present(graph)
    st.write('Asia Components → Andes Copper:', 'Present' if active else 'Removed')
    a,b = st.columns(2)
    if a.button('Remove dependency', disabled=not active):
        set_dependency(graph, False)
        for key in ('answer','briefing','scenario_answer'): st.session_state.pop(key, None)
        st.rerun()
    if b.button('Restore original dependency', disabled=active):
        set_dependency(graph, True)
        for key in ('answer','briefing','scenario_answer'): st.session_state.pop(key, None)
        st.rerun()
    if st.button('Ask the same question', type='primary'):
        context = as_json(dependencies(graph))
        st.session_state['scenario_answer'] = Assistant().explain(QUESTION, context)
    if 'scenario_answer' in st.session_state:
        st.markdown(st.session_state['scenario_answer'])
    st.caption('This page uses a fixed graph query so the before/after change is deterministic. It does not simulate actual disruption or claim risk has disappeared.')


def main():
    st.set_page_config(page_title='Enterprise Brain', page_icon='🧠', layout='wide')
    st.title('Enterprise Brain')
    st.caption('Connected business knowledge for enterprise AI · supply-chain example')
    pages = {'Business Overview': overview, 'Knowledge Explorer': explorer, 'Ask the Enterprise': questions, 'Living Knowledge': living}
    page = st.sidebar.radio('Explore', list(pages))
    st.sidebar.caption('Model: '+get_settings().llm_model)
    try:
        with Graph() as graph:
            pages[page](graph)
    except Exception as exc:
        st.error(f'{type(exc).__name__}: {exc}')
        st.caption('Check .env, Docker and the seeded demo graph. AI features also require an API key.')


if __name__ == '__main__':
    main()
