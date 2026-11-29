"""Display native graph evidence, with no reconstructed or invented edges."""
import html
import json

COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#a78bfa', '#fb7185', '#94a3b8']


def graph_html(evidence):
    from pyvis.network import Network
    net = Network(height='520px', width='100%', directed=True, bgcolor='#101827', font_color='#e5e7eb', cdn_resources='in_line')
    types = sorted({label for n in evidence['nodes'] for label in n['labels']})
    for n in evidence['nodes']:
        props = n['properties']
        label = n['labels'][0] if n['labels'] else 'Entity'
        name = str(props.get('name') or props.get('id') or label)
        net.add_node(n['id'], label=name, color=COLORS[types.index(label)%len(COLORS)] if label in types else COLORS[0],
                     title=html.escape(json.dumps(props, default=str)), shape='dot', size=18)
    for r in evidence['relationships']:
        net.add_edge(r['source'], r['target'], label=r['type'], title=html.escape(json.dumps(r['properties'], default=str)), color='#718096', arrows='to')
    return net.generate_html(notebook=False)
