"""Three views: connected knowledge, context comparison and measured evaluation."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import streamlit.components.v1 as components
from config import ROOT, RESULTS_DIR, get_settings
from context.common import load_tables
from context.compare import run_one
from context.providers import CSVContext, SemanticContext, SQLContext
from retriever.graph_retriever import GraphRetriever
from llm.answer_generator import AnswerGenerator

LABEL_COLORS = {
    "Supplier": "#E8743B",
    "Product": "#2C7FB8",
    "Component": "#16A085",
    "Contract": "#F4C20D",
    "Customer": "#8E44AD",
    "Facility": "#7F8C8D",
    "BusinessTerm": "#2C3E50",
}


def _graph_html(node_rows, edge_rows, hi_nodes: set, hi_edges: set) -> str:
    """Build an interactive vis.js graph (pyvis) as self-contained HTML."""
    from pyvis.network import Network

    net = Network(height="600px", width="100%", directed=True,
                  bgcolor="#ffffff", font_color="#222222", cdn_resources="in_line")
    net.barnes_hut(gravity=-7000, central_gravity=0.3, spring_length=120)
    highlighting = bool(hi_nodes)

    for r in node_rows:
        nid, label = r["id"], (r["name"] or r["label"])
        base = LABEL_COLORS.get(r["label"], "#999999")
        if highlighting and nid not in hi_nodes:
            color, size = "#E3E8EC", 10          # dim nodes outside the route
        else:
            color, size = base, (26 if highlighting else 18)
        net.add_node(nid, label=label, color=color, size=size,
                     title=f"{r['label']}: {label}")

    for r in edge_rows:
        on_route = r["id"] in hi_edges
        if on_route:
            color, width = "#E8743B", 4
        elif highlighting:
            color, width = "#E3E8EC", 1
        else:
            color, width = "#9aa6b2", 1
        net.add_edge(r["source"], r["target"], label=r["rel"],
                     color=color, width=width, font={"size": 10, "color": "#7f8c8d"})

    return net.generate_html(notebook=False)


HERO = [
    "Which upstream suppliers are directly depended on by both Global Metals Ltd and Asia Components Co?",
    "Which customers are potentially exposed to Andes Copper Mining through its own outputs or suppliers that depend on it within four supplier hops? Include direct supply and component paths.",
    "Which suppliers meet our glossary definition of Critical Supplier, and why?",
    "Which customers buy products directly supplied by a Critical Supplier (using our glossary definition) or containing components it produces? Exclude upstream dependencies.",
]


def graph_view():
    st.subheader("From enterprise data to connected knowledge")
    tables = load_tables()
    left, right = st.columns([2, 3])
    with left:
        name = st.selectbox("Source table", list(tables))
        st.dataframe(tables[name], hide_index=True)
        st.caption("Entity tables become nodes; junction tables become typed edges.")
    with right:
        if st.button("Load live Neo4j graph"):
            from retriever.graph_retriever import build_graph
            try:
                graph = build_graph()
                nodes = graph.query("MATCH (n) RETURN elementId(n) AS id, labels(n)[0] AS label, coalesce(n.name,n.id,'') AS name")
                edges = graph.query("MATCH (a)-[r]->(b) RETURN elementId(r) AS id, elementId(a) AS source, elementId(b) AS target, type(r) AS rel")
                st.session_state["full_graph"] = (nodes, edges)
                close = getattr(graph, "close", None)
                if callable(close): close()
            except Exception as exc:
                st.error(str(exc))
        if "full_graph" in st.session_state:
            nodes, edges = st.session_state["full_graph"]
            components.html(_graph_html(nodes, edges, set(), set()), height=620)
            st.caption(f"{len(nodes)} nodes · {len(edges)} relationships")
    st.markdown("**Business definitions**")
    st.dataframe(tables["business_terms"], hide_index=True)


def evidence_view(edges):
    if not edges:
        st.caption("No explicit path evidence returned. Scalar and glossary queries may not require paths.")
        return
    nodes = {}
    for edge in edges:
        for side in ("source", "target"):
            key = edge[side + "_id"]
            nodes[key] = {"id": key, "name": str(edge[side]), "label": "Evidence"}
    graph_edges = [{"id": e["edge_id"], "source": e["source_id"], "target": e["target_id"], "rel": e["relationship"]} for e in edges]
    components.html(_graph_html(list(nodes.values()), graph_edges, set(nodes), {e["id"] for e in graph_edges}), height=620)
    st.caption("Edges returned by the original Cypher query. This is retrieved evidence, not proof of every answer claim.")


def compare_view():
    st.subheader("Same LLM. Different enterprise context.")
    preset = st.selectbox("Business scenario", HERO + ["Custom question"])
    question = st.text_area("Question", value="" if preset == "Custom question" else preset, key="question_" + str(HERO.index(preset) if preset in HERO else "custom"))
    choices = st.multiselect("Context strategies", ["Raw CSV", "Semantic RAG", "Text-to-SQL", "Neo4j KG"], default=["Neo4j KG"])
    if st.button("Run comparison", type="primary", disabled=not question.strip() or not choices):
        results = []
        with st.spinner("Retrieving enterprise knowledge and generating answers…"):
            try:
                generator = AnswerGenerator()
                classes = {"Raw CSV": CSVContext, "Semantic RAG": SemanticContext, "Text-to-SQL": SQLContext, "Neo4j KG": GraphRetriever}
                for name in choices:
                    provider = None
                    try:
                        provider = classes[name]()
                        results.append(run_one(provider, generator, question))
                    except Exception as exc:
                        results.append({"method":name,"question":question,"status":"error","error":str(exc)})
                    finally:
                        if provider is not None and hasattr(provider, "close"):
                            provider.close()
                st.session_state["comparison"] = results
            except Exception as exc:
                st.error(str(exc))
    results = st.session_state.get("comparison", [])
    if not results:
        return
    st.caption("Results for: " + results[0]["question"])
    for row, tab in zip(results, st.tabs([r["method"] for r in results])):
        with tab:
            if row["status"] == "error":
                st.error(row.get("error", "Unknown error")); continue
            st.markdown(row["answer"])
            st.caption("Model-reported status: " + row["status"] + " (not independently verified)")
            a,b = st.columns(2)
            a.metric("Context tokens (estimated)", row.get("context_tokens") if row.get("context_tokens") is not None else "N/A")
            b.metric("End-to-end latency", f'{row["latency_s"]:.2f}s')
            with st.expander("Exact context sent to the answer model", expanded=True):
                st.code(row["text"], language="text")
            if row.get("query"):
                with st.expander("Generated query"):
                    st.code(row["query"], language="sql" if row["method"] == "Text-to-SQL" else "cypher")
            if row["method"] == "Neo4j KG":
                evidence_view(row.get("evidence", []))


def evaluation_view():
    st.subheader("Reproducible evaluation")
    st.caption("20 fixed questions. Exact structured-answer scoring; explanations require human review.")
    cases = json.loads((ROOT / "evaluation" / "benchmark.json").read_text())
    with st.expander("Benchmark questions and expected answers"):
        st.dataframe(cases)
    file = RESULTS_DIR / "benchmark_run.json"
    if not file.exists():
        st.info("No new benchmark results yet. Run the command below; no illustrative metrics are shown as real results.")
        st.code("uv run python -m evaluation.evaluate", language="bash")
        return
    run = json.loads(file.read_text())
    st.caption(f"Model: {run['model']} | {run['timestamp']}")
    st.dataframe(run["summary"], hide_index=True)
    with st.expander("Individual observations"):
        st.dataframe([{k:r.get(k) for k in ("id","method","status","exact","recall","answer","expected_values","error")} for r in run["results"]])


def main():
    st.set_page_config(page_title="Enterprise Knowledge Layer", layout="wide")
    st.title("Enterprise Knowledge Layer")
    st.caption("Facts · relationships · business meaning — supplied as context at inference time")
    st.sidebar.write(f"Model: `{get_settings().llm_model}`")
    view = st.sidebar.radio("Explore", ["Knowledge Graph", "AI Comparison", "Evaluation"])
    {"Knowledge Graph":graph_view,"AI Comparison":compare_view,"Evaluation":evaluation_view}[view]()

if __name__ == "__main__":
    main()
