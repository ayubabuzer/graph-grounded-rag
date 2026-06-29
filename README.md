# Graph-Grounded RAG: Knowledge-Graph-Augmented LLM for Enterprise Intelligence

> Ask business questions in plain English. **LangChain** turns each question into a **Cypher** query over a **Neo4j** knowledge graph, runs it, and grounds an **LLM** on the rows it returns — so answers are accurate, explainable and traceable to the exact query that produced them.

This is a compact, production-shaped proof-of-concept for **Graph-Grounded RAG**: retrieval-augmented generation where the retriever is a graph database queried with LLM-generated Cypher (text-to-Cypher), instead of a vector store of flat text chunks.

A generic **supply-chain** dataset is the worked example, but nothing in the code is specific to it — point the same pipeline at any Neo4j graph and it works, because the Cypher is generated from the live schema.

---

## Why a graph instead of vanilla RAG?

Classic vector RAG retrieves isolated text chunks. It is fine for single-hop lookups but struggles the moment a question needs to **join facts across relationships** — e.g. *"which customers are exposed to high-risk suppliers through shared components?"* That answer lives in no single chunk.

A **knowledge graph** encodes those relationships explicitly. Graph-Grounded RAG asks the LLM to write a Cypher query against the schema, retrieves the exact sub-graph the question needs, and answers from it. Every answer carries the **generated Cypher** and the **rows** it returned, so it is auditable end to end.

---

## How it works

The pipeline has two phases — **build** the graph from structured data, then
**query** it with an LLM:

```
BUILD (once)                          QUERY (per question)
────────────                          ───────────────────
data/supplychain/*.csv                question (plain English)
  (entity + junction tables)            │
        │  ingestion/generate_graph.py  ▼
        │  (ETL: parameterised Cypher)  LangChain GraphCypherQAChain
        ▼                                 • reads the live Neo4j schema
   Neo4j knowledge graph  ───────────▶    • prompt engineering -> Cypher (text-to-Cypher)
   (nodes + relationships)                • runs the Cypher against Neo4j
                                          • LLM answers from the returned rows
                                          │
                                          ▼
                                 answer + generated Cypher + rows (provenance)
```

1. **Translate structured data → graph.** `ingestion/generate_graph.py` turns the
  CSV tables into Neo4j nodes and relationships (the ETL step).
2. **Apply the graph to the LLM.** For each question, a tuned Cypher-generation
  prompt + the live schema let the LLM write Cypher (text-to-Cypher); the rows it
   returns are what the LLM is allowed to answer from.

Graph-Grounded RAG architecture: build (ETL) phase loads CSV tables into Neo4j; query phase turns each question into Cypher and answers from the rows returned

The whole retriever is a thin wrapper around LangChain's `GraphCypherQAChain`
(`retriever/graph_retriever.py`). There is no hand-written query routing — the LLM
generates the Cypher from the schema, which is what makes the system generic.

### The knowledge-graph schema

The worked example models a supply chain — node labels (suppliers, products,
components, contracts, customers, facilities, business terms) and the typed
relationships connecting them:

Knowledge-graph schema: node labels and the relationship types that connect them

---

## Quickstart

You need **Docker** (for Neo4j) and an **OpenAI API key**.

```bash
git clone <your-fork-url> graph-grounded-rag
cd graph-grounded-rag
make install

# 1. Start Neo4j locally (give it ~15-20s on first boot to become ready)
make neo4j-up

# 2. Configure credentials
cp .env.example .env
#   set OPENAI_API_KEY in .env (NEO4J_* defaults match docker-compose.yml)

# 3. Translate the structured CSV dataset into the Neo4j graph (ETL step)
#    (requires step 1 — if Neo4j is not up, make seed will tell you)
make seed

# 4. Ask questions in the terminal
make demo                              # curated hero questions
python demo.py --compare               # plain LLM vs Graph-Grounded RAG, side by side
python demo.py --briefing              # deterministic graph summary
python demo.py "Which customers are exposed to suppliers in China?"

# 5. Launch the interactive UI
make app

# 6. (Optional) Generate a question set + both answers for you to judge
make review
# or: python -m evaluation.human_review --n 30
```

The Makefile wraps the same commands (`make app` → `streamlit run app/streamlit_app.py`, etc.) — use it for day-to-day runs. The raw `python`/`streamlit` invocations above are kept where you need flags (`--compare`, `--n 30`) that `make` does not expose yet. Run `make help` for the full list.

---

## Evaluation (human-in-the-loop)

Evaluation is deliberately kept to a single, honest format: an LLM generates a
question set grounded **only** in the data, plus a human judge. There is no
automatic scorer to game.

```bash
python -m evaluation.human_review --n 30
```

This:

1. **Generates** a realistic mix of questions from the actual data — single-hop,
  multi-hop, and a few deliberately *unanswerable* ones (plausible questions about
   facts that aren't in the dataset). The unanswerable ones let you check that each
   "I don't know" is **legitimate** — i.e. the system abstained because the data
   genuinely doesn't support an answer, not because it failed.
2. **Answers each one twice** — with the knowledge graph (Graph-Grounded RAG) and without it
  (the same model, no graph access).
3. **Writes `evaluation/results/human_review.json`** with both answers, the
  generated Cypher, the `category`, an `expectation`, and empty `your_verdict` /
   `notes` fields for **you** to score (`correct` | `incorrect` | `partial`).

A small, human-judged example run is committed at
`[evaluation/results/sample_review.json](evaluation/results/sample_review.json)`
(5 questions). It includes two multi-hop cases where Graph-Grounded RAG's grounded answer
was actually **more complete than the auto-generated expectation** — caught during
human review — and one *unanswerable* case where the system correctly abstains.

Because the Cypher is generated live by the LLM, exact numbers vary slightly
between runs; the consistent finding is that grounding the model in the graph
sharply improves accuracy on **multi-hop** questions, where the answer must be
assembled from multiple relationships.

---

## Modules at a glance

The project is small on purpose. Each piece does one thing:


| Path                               | What it does                                                                                                                                                                                                                                                  |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                        | Loads the four required settings (`NEO4J_`*, `OPENAI_API_KEY`) from `.env`/env and fails fast if any are missing.                                                                                                                                             |
| `data/supplychain/*.csv`           | **The data, as structured tables** — entity tables (suppliers, products, components, contracts, customers, facilities, business terms) and junction tables (produces, part_of, supplies, sold_to, …). **Swap these to load a different domain.**              |
| `graph/schema.cypher`              | Neo4j constraints + indexes. Applied first by the loader.                                                                                                                                                                                                     |
| `ingestion/generate_graph.py`      | **The ETL step.** Translates the CSV tables into graph nodes + relationships via parameterised Cypher (`UNWIND`). Declarative mapping; injection-safe.                                                                                                        |
| `retriever/graph_retriever.py`     | **The core.** Thin wrapper around LangChain `GraphCypherQAChain`: reads the live schema, the LLM writes Cypher, runs it, returns the Cypher + rows + answer.                                                                                                  |
| `llm/graph_grounded_rag.py`        | The public engine. Calls the retriever and packages everything into a `GraphGroundedRAGResponse` (answer, generated Cypher, rows, provenance, grounded flag, latency).                                                                                        |
| `llm/baseline.py`                  | `VanillaLLM` — the same model with **no** graph access; the control used in the demo's compare mode and the evaluation.                                                                                                                                       |
| `llm/briefing.py`                  | A deterministic graph summary built from a few fixed, known-good Cypher queries (a reliable demo opener).                                                                                                                                                     |
| `evaluation/human_review.py`       | Generates a data-grounded question set (single-hop, multi-hop, and unanswerable), answers each with and without the graph, and writes `results/human_review.json` for a human to judge.                                                                       |
| `app/streamlit_app.py`             | Interactive UI with four modes: **ask** (answer + the live graph, with the answer's route highlighted and a toggle back to the full graph), compare (same model ± graph), **data → graph** (CSV tables rendered as the live Neo4j graph), and graph briefing. |
| `demo.py`                          | One-command terminal demo (`--compare`, `--briefing`, or a free-text question).                                                                                                                                                                               |
| `tests/test_graph_grounded_rag.py` | Live smoke tests that auto-skip when credentials aren't set.                                                                                                                                                                                                  |


The two things that matter most: `retriever/graph_retriever.py` (how retrieval
works) and `data/supplychain/*.csv` + `ingestion/generate_graph.py` (the data and
how it becomes a graph). Everything else is the engine, the no-graph control,
human-review evaluation or UI.

---

## Using your own data

The pipeline is domain-agnostic:

1. Replace the CSV tables in `data/supplychain/` with your own entity and junction
  tables, update `graph/schema.cypher`, and adjust the `NODES`/`RELATIONSHIPS`
   mapping in `ingestion/generate_graph.py` to match.
2. Re-run `python -m ingestion.generate_graph`.

No retriever code changes — the LLM generates Cypher from whatever schema is in
Neo4j.

---

## Security note

The retriever uses LangChain's `GraphCypherQAChain` with
`allow_dangerous_requests=True` because the LLM generates Cypher that runs against
the database. For any real deployment, connect with a **read-only Neo4j user/role**
so generated queries cannot mutate data. See `retriever/graph_retriever.py`.

---

## License

MIT — see `[LICENSE](LICENSE)`.

---

*Public, reproducible proof-of-concept demonstrating knowledge-graph-augmented LLM reasoning with LangChain and Neo4j. Some code in this repository was generated with AI assistance and reviewed by the author.*