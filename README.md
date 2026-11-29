# Enterprise Knowledge Layer

**Same enterprise data. Same LLM. Different context.**

Can a knowledge graph make an enterprise AI system more knowledgeable, context-aware and explainable without retraining its model?

This small proof of concept connects synthetic supply-chain records and business definitions in Neo4j. It compares four ways of supplying enterprise knowledge to an LLM rather than comparing a graph against a model that has no enterprise data.

```mermaid
flowchart LR
    D[Same enterprise CSVs] --> C[Raw CSV]
    D --> V[Semantic retrieval]
    D --> S[SQLite / Text-to-SQL]
    D --> G[Neo4j / Text-to-Cypher]
    C --> A[Shared answer generator]
    V --> A
    S --> A
    G --> A
    A --> R[Answer and context]
    G --> E[Retrieved relationship evidence]
```

## See the idea in three questions

1. **Hidden dependency:** Which upstream suppliers are directly depended on by both Global Metals Ltd and Asia Components Co? The recorded common supplier is Andes Copper Mining.
2. **Connected knowledge:** Which customers are potentially exposed to Andes Copper Mining through its own outputs or suppliers that depend on it within four supplier hops? Include direct supply and component paths. The dataset contains four potentially exposed customers under this definition.
3. **Enterprise meaning:** Which suppliers meet our glossary definition of Critical Supplier, and why? The synthetic policy requires recorded high criticality **and** a high-risk contract. Asia Components Co and Shenzhen Microchips Inc meet it.

The figures and classifications above are reference answers derived from the CSV data, not measurements of model performance. Potential dependency exposure does not imply certain disruption or financial loss.

## Why a knowledge graph?

Neo4j can traverse explicit relationships rather than asking the answer model to reconstruct joins from raw records. For example:

```text
Global Metals Ltd --DEPENDS_ON--> Andes Copper Mining
Asia Components Co --DEPENDS_ON--> Andes Copper Mining
```

A graph query can return these actual edges alongside its results. The LLM receives readable facts and relationship triples; internal element IDs are used only for evidence visualisation. The UI never invents evidence by searching for shortest paths after the query.

Business definitions are stored as `BusinessTerm` nodes and retrieved from Neo4j. The other context providers receive the same definitions from the source CSV for a fair comparison. A definition does not automatically become an executable rule: the query generator and answer model must interpret it. The synthetic Critical Supplier policy uses existing recorded attributes, not an inferred risk score.

## Quickstart

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Docker Compose, and obtain an OpenAI API key. Python 3.11 is the recommended version.

```bash
uv sync
cp .env.example .env
# Edit .env and enter OPENAI_API_KEY.
docker compose up -d
# Once Neo4j is ready:
uv run python -m ingestion.generate_graph
uv run streamlit run app/streamlit_app.py
```

The uploaded V2 snapshot includes `pyproject.toml` and `.python-version` but no verified `uv.lock`: the editing environment could not reach the package registry. The first successful `uv sync` resolves and creates the lockfile locally. Commit it, then use `uv sync --locked` for reproducible runs. `requirements.legacy.txt` is retained only for historical reference, not the new installation instructions.

Use a fresh, isolated **sample** Neo4j database. The loader merges records; it does not delete obsolete rows from a previously modified database. Never use this demo with sensitive enterprise data or privileged production credentials. Generated Cypher is checked with EXPLAIN and run in read access mode, but these checks are not a complete security boundary. The included Community Docker setup uses a demo administrator account; use database-enforced read-only permissions where supported. OpenAI receives the retrieved data and, for graph query generation, schema examples. Only synthetic data should be used here.

### Explore the app

- **Knowledge Graph:** inspect source records, definitions and the live graph.
- **AI Comparison:** choose a business question and one or more context strategies. Inspect the exact context, generated query, answer, estimated tokens, latency and actual returned graph edges.
- **Evaluation:** inspect the fixed benchmark and real recorded results, when available.

## Four comparable context strategies

| Strategy | Retrieval |
|---|---|
| Raw CSV | Full CSV records, including junction tables |
| Semantic RAG | In-memory cosine search over embeddings of named records and relationships (top 12) |
| Text-to-SQL | SQLite tables, generated read-only SQL, query results |
| Neo4j KG | Generated read-only Cypher, query facts and explicit matched relationship evidence |

All use one answer generator and model setting (`GRAPH_GROUNDED_RAG_LLM_MODEL`, default `gpt-4o`). SQL and Cypher also use the same model for query generation. The embedding model is `text-embedding-3-small`. No separate vector service is needed. Graph and SQL query generation can fail; failures are recorded, not silently turned into successful answers. Semantic search has an explicit top-k budget, whereas CSV receives all records; report this design choice when interpreting results.

## Evaluate

```bash
uv run python -m evaluation.evaluate --limit 2  # small live smoke run
uv run python -m evaluation.evaluate            # all 20 questions × 4 strategies
uv run pytest -q                               # offline tests + configured live tests
```

`evaluation/benchmark.json` contains 20 questions with expected values derived from the source records. The evaluation saves individual answers, context, queries, retrieval and generation timing, model-reported status, and exact match / set precision / recall / F1 to `evaluation/results/benchmark_run.json`. For unanswerable questions, correct abstention is required. Context token counts are estimates for the supplied context, not the full end-to-end bill; query and answer token usage are logged where provided. Embedding index construction is included in the first semantic retrieval's time; subsequent retrievals reuse it. Provider setup is excluded from per-question latency. Review the natural-language explanations and evidence paths manually; the automated score measures structured requested values and status, not claim-level faithfulness.

No new live benchmark was run in the editing environment. The prior `sample_review.json` and `evaluation/human_review.py` are historical no-context comparisons, not evidence that Neo4j outperforms SQL or semantic retrieval. Publish actual results and limitations only after running and reviewing the new benchmark. A small benchmark is a demonstration, not a statistically conclusive general claim.

## Code map

- `ingestion/generate_graph.py`: existing CSV-to-Neo4j loader with relationship-count checks.
- `retriever/graph_retriever.py`: independent graph retrieval and evidence extraction.
- `context/`: shared context contract, CSV, semantic and SQL providers, comparison runner.
- `llm/answer_generator.py`: one answer model and prompt for all methods.
- `llm/graph_grounded_rag.py`: compatibility wrapper for the original graph demo.
- `evaluation/`: fixed benchmark, evaluator and historical review.
- `app/streamlit_app.py`: three-view demonstration.
- `tests/`: deterministic offline tests and optional live smoke tests.

## Scope and limitations

This is an experiment in using a knowledge graph as a reusable enterprise context layer, not a new GraphRAG algorithm or a production system. SQL can perform recursive joins; semantic retrieval may perform well; full CSV context may be sufficient on small datasets. Graph quality, query correctness and LLM interpretation all affect the result. A graph relationship is evidence from the source dataset, not proof of the truth of every LLM claim. The PoC is intentionally small so its assumptions, behaviour and trade-offs can be inspected.

Original project and article: [graph-grounded-rag](https://github.com/ayubabuzer/graph-grounded-rag) · [Teaching LLMs Your Business](https://medium.com/@ayub.zer/teaching-llms-your-business-how-knowledge-graphs-boosted-multi-hop-reasoning-from-0-to-80-c82d28924309)

MIT licence.
