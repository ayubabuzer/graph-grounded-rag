"""Graph-Grounded RAG Enterprise Intelligence — interactive demo.

Run with:
    streamlit run app/streamlit_app.py

Modes:
  - Ask Graph-Grounded RAG  : question -> generated Cypher -> grounded answer + rows
  - Compare: same model     : the same question with and without the graph
  - Data -> Graph           : structured CSV tables rendered as the live Neo4j graph
  - Graph briefing          : a deterministic summary of the graph (always works)

Requires NEO4J_* and OPENAI_API_KEY (see README).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from config import ROOT, get_settings

DATA_DIR = ROOT / "data" / "supplychain"

HERO_QUESTIONS = [
    "Which customers are exposed to high-risk suppliers?",
    "Which products are affected if Asia Components Co fails?",
    "What are the single points of failure in the supply chain?",
    "Which customers are exposed to suppliers in China?",
    "What is Customer Exposure?",
    "Which suppliers are based in Japan?",  # grounded-abstention trap (no answer)
]

# Structured source tables: entity tables become nodes, junction tables become edges.
DATA_TABLES = {
    "Suppliers (entities)": "suppliers.csv",
    "Products (entities)": "products.csv",
    "Components (entities)": "components.csv",
    "Contracts (entities)": "contracts.csv",
    "Customers (entities)": "customers.csv",
    "Facilities (entities)": "facilities.csv",
    "Business terms (entities)": "business_terms.csv",
    "PRODUCES (relationships)": "produces.csv",
    "PART_OF / bill of materials (relationships)": "part_of.csv",
    "SUPPLIES (relationships)": "supplies.csv",
    "HAS_CONTRACT (relationships)": "has_contract.csv",
    "SOLD_TO (relationships)": "sold_to.csv",
    "DEPENDS_ON (relationships)": "depends_on.csv",
    "OPERATES (relationships)": "operates.csv",
}

# One colour per node label, so the graph reads at a glance (Neo4j-Browser style).
LABEL_COLORS = {
    "Supplier": "#E8743B",
    "Product": "#2C7FB8",
    "Component": "#16A085",
    "Contract": "#F4C20D",
    "Customer": "#8E44AD",
    "Facility": "#7F8C8D",
    "BusinessTerm": "#2C3E50",
}


@st.cache_data(show_spinner=False)
def _fetch_graph_elements():
    """Pull the whole (small) graph from Neo4j as node and edge rows."""
    graph = get_engine().retriever.graph
    nodes = graph.query(
        "MATCH (n) RETURN elementId(n) AS id, labels(n)[0] AS label, "
        "coalesce(n.name, n.id, '') AS name"
    )
    edges = graph.query(
        "MATCH (a)-[r]->(b) RETURN elementId(r) AS id, elementId(a) AS source, "
        "elementId(b) AS target, type(r) AS rel"
    )
    return nodes, edges


@st.cache_data(show_spinner=False)
def _answer(question: str):
    """Answer a question (cached, so re-runs/toggles don't re-call the LLM)."""
    return get_engine().answer(question)


@st.cache_data(show_spinner=False)
def _route_ids(question: str):
    """Find the sub-graph behind an answer: the route the query traversed.

    Provenance nodes = entities that appear in the returned rows. We also pull the
    shortest connecting paths between them so the *intermediate* hops light up too,
    not just the endpoints. Returns (node_ids, edge_ids) as lists (cache-friendly).
    """
    response = _answer(question)
    names = {
        v.strip()
        for row in (response.facts or [])
        for v in row.values()
        if isinstance(v, str) and v.strip()
    }
    if not names:
        return [], []

    graph = get_engine().retriever.graph
    seeds = graph.query(
        "MATCH (n) WHERE n.name IN $names OR n.id IN $names RETURN elementId(n) AS id",
        {"names": list(names)},
    )
    seed_ids = [r["id"] for r in seeds]
    hi_nodes, hi_edges = set(seed_ids), set()
    if len(seed_ids) >= 2:
        paths = graph.query(
            "MATCH (a) WHERE elementId(a) IN $ids "
            "MATCH (b) WHERE elementId(b) IN $ids AND elementId(a) < elementId(b) "
            "MATCH p = shortestPath((a)-[*..6]-(b)) "
            "RETURN [n IN nodes(p) | elementId(n)] AS ns, "
            "[r IN relationships(p) | elementId(r)] AS rs",
            {"ids": seed_ids},
        )
        for row in paths:
            hi_nodes.update(row["ns"])
            hi_edges.update(row["rs"])
    return list(hi_nodes), list(hi_edges)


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


@st.cache_resource
def get_engine():
    from llm.graph_grounded_rag import GraphGroundedRAG

    return GraphGroundedRAG()


@st.cache_resource
def get_vanilla():
    from llm.baseline import VanillaLLM

    return VanillaLLM()


def _ask_view(question: str) -> None:
    import streamlit.components.v1 as components

    with st.spinner("Generating Cypher and querying the graph ..."):
        response = _answer(question)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        if not response.grounded:
            st.warning("The graph query returned no rows — the model abstains "
                       "instead of guessing.")
        st.markdown(f"**{response.answer}**")
        st.subheader("Retrieved graph facts")
        if response.facts:
            st.dataframe(response.facts, use_container_width=True)
        else:
            st.write("_No rows returned._")
    with right:
        st.subheader("Generated Cypher")
        st.code(response.cypher or "—", language="cypher")
        st.caption(f"Latency: {response.latency_s:.2f}s")

    st.divider()
    head, ctrl = st.columns([3, 2])
    with head:
        st.subheader("Knowledge graph")
    with ctrl:
        show_route = st.toggle(
            "Highlight the route", value=True,
            help="On: highlight the sub-graph behind this answer. Off: full graph.",
        )

    node_rows, edge_rows = _fetch_graph_elements()
    hi_nodes, hi_edges = set(), set()
    if show_route:
        ns, es = _route_ids(question)
        hi_nodes, hi_edges = set(ns), set(es)
        if hi_nodes:
            st.caption("Highlighted nodes + orange edges = the route this answer "
                       "was built from. Toggle off to see the full dataset.")
        else:
            st.caption("No specific entities to highlight for this answer — showing "
                       "the full graph.")
    else:
        st.caption("Showing the full knowledge graph. Toggle on to trace this "
                   "answer's route.")

    html = _graph_html(node_rows, edge_rows, hi_nodes, hi_edges)
    components.html(html, height=620, scrolling=False)


def _compare_view(question: str) -> None:
    engine, vanilla = get_engine(), get_vanilla()
    model = get_settings().llm_model
    left, right = st.columns(2)
    with left:
        st.subheader(f"{model} — no graph")
        with st.spinner("Asking the model directly ..."):
            st.markdown(vanilla.answer(question))
        st.caption("Same model, no database access — answers from general knowledge only.")
    with right:
        st.subheader(f"{model} + knowledge graph")
        with st.spinner("Generating Cypher and querying the graph ..."):
            response = engine.answer(question)
        if not response.grounded:
            st.warning("No rows returned — Graph-Grounded RAG abstains.")
        st.markdown(f"**{response.answer}**")
        st.code(response.cypher or "—", language="cypher")


def _briefing_view() -> None:
    from llm.briefing import graph_briefing

    engine = get_engine()
    st.subheader("Graph briefing")
    st.caption("A deterministic summary from fixed queries — always available.")
    for line in graph_briefing(engine.retriever.graph):
        st.markdown(f"- {line}")


def _legend_html() -> str:
    chips = [
        f"<span style='background:{color};color:#fff;padding:2px 8px;"
        f"border-radius:10px;margin-right:6px;font-size:0.8rem'>{label}</span>"
        for label, color in LABEL_COLORS.items()
    ]
    return "<div style='line-height:2'>" + "".join(chips) + "</div>"


def _graph_view() -> None:
    import pandas as pd
    import streamlit.components.v1 as components

    st.subheader("From structured tables to a knowledge graph")
    st.caption(
        "The *same* data, two ways. On the left, the structured CSV source tables. "
        "On the right, the live Neo4j knowledge graph the loader builds from them — "
        "entity tables become **nodes**, junction tables become **relationships**."
    )

    route_q = st.selectbox(
        "Highlight the route behind a question (optional)",
        ["— show the full graph —"] + HERO_QUESTIONS,
    )

    node_rows, edge_rows = _fetch_graph_elements()
    hi_nodes: set = set()
    hi_edges: set = set()
    if route_q != "— show the full graph —":
        with st.spinner("Answering and tracing the route through the graph ..."):
            response = _answer(route_q)
            ns, es = _route_ids(route_q)
        hi_nodes, hi_edges = set(ns), set(es)
        if hi_nodes:
            st.success(f"**Answer:** {response.answer}")
            st.caption("The highlighted nodes and orange edges below are the "
                       "sub-graph this answer was built from — the route the "
                       "Cypher query traversed.")
        else:
            st.warning("No rows returned — nothing to highlight (the model "
                       "abstains rather than guessing).")
        if response.cypher:
            st.code(response.cypher, language="cypher")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Structured source data** &nbsp;`data/supplychain/`")
        choice = st.selectbox("Pick a table", list(DATA_TABLES))
        df = pd.read_csv(DATA_DIR / DATA_TABLES[choice])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df)} rows. Entity tables → nodes; junction tables → edges.")
        st.markdown("**Node types**", help="Colour coding used in the graph.")
        st.markdown(_legend_html(), unsafe_allow_html=True)

    with right:
        st.markdown("**Live Neo4j knowledge graph**")
        html = _graph_html(node_rows, edge_rows, hi_nodes, hi_edges)
        components.html(html, height=620, scrolling=False)
        st.caption(
            f"{len(node_rows)} nodes · {len(edge_rows)} relationships. Drag a node "
            "to explore; arrows show relationship direction."
        )


def main() -> None:
    st.set_page_config(page_title="Graph-Grounded RAG Enterprise Intelligence", layout="wide")
    st.title("Graph-Grounded RAG Enterprise Intelligence")
    st.caption("LangChain turns each question into a Cypher query over a Neo4j "
               "knowledge graph; answers are grounded in the rows it returns.")

    settings = get_settings()
    if not settings.configured:
        st.error("Missing configuration. Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD "
                 "and OPENAI_API_KEY in a .env file, then seed Neo4j with "
                 "`python -m ingestion.generate_graph`. See the README.")
        return

    with st.sidebar:
        st.header("Mode")
        mode = st.radio("View", ["Ask Graph-Grounded RAG", "Compare: same model \u00b1 graph",
                                 "Data \u2192 Graph", "Graph briefing"])
        st.write(f"**LLM:** `{settings.llm_model}`  |  **Graph:** Neo4j")
        st.divider()
        if mode in ("Ask Graph-Grounded RAG", "Compare: same model \u00b1 graph"):
            st.subheader("Try a question")
            for ex in HERO_QUESTIONS:
                if st.button(ex, use_container_width=True):
                    st.session_state["question"] = ex

    if mode == "Graph briefing":
        _briefing_view()
        return

    if mode == "Data \u2192 Graph":
        _graph_view()
        return

    question = st.text_input("Ask a business question:",
                             value=st.session_state.get("question", HERO_QUESTIONS[0]))
    if not question:
        return

    if mode == "Compare: same model \u00b1 graph":
        _compare_view(question)
    else:
        _ask_view(question)


if __name__ == "__main__":
    main()
