# V2 implementation notes

This snapshot evolves the uploaded project; no changes were pushed to GitHub.

## What changed

1. Added `pyproject.toml` and `.python-version`; Makefile and README use uv. Original requirements remain as `requirements.legacy.txt` for reference.
2. Separated graph retrieval from answer generation. The retriever now generates Cypher, executes it, returns rows and actual relationship evidence. `AnswerGenerator` owns the shared prompt.
3. Added raw CSV, in-memory semantic and SQLite context providers. All four receive the same source facts and glossary definitions.
4. Added a synthetic Critical Supplier definition using existing supplier and contract attributes; no extra graph node types were necessary.
5. Replaced post-hoc shortest-path highlighting with evidence returned by the original query.
6. Added 20 fixed source-derived benchmark questions, one evaluator, and actual-results-only UI.
7. Retained original data, licence, original historical evaluation files and compatibility graph response wrapper. Updated demo and README.

## Validation performed in editing environment

- `python -m pytest -q`: 10 passed, 2 skipped (live tests require configuration).
- `python -m compileall -q .`: passed.
- SQL read-only query and recursive dependency examples exercised against the actual CSV records in SQLite.
- No Docker binary, live Neo4j, configured API key or installed LangChain packages were available here. No live LLM queries, Neo4j Cypher execution, Streamlit browser test or benchmark was performed.
- `uv lock` could not resolve the dependencies because registry access was unavailable and the local package cache lacked langchain-neo4j. No fabricated lockfile is included. Run `uv sync` locally and commit the resulting `uv.lock` after checking the application.

## Suggested first local checks

Run `uv sync`, configure `.env`, start the isolated Neo4j sample database, seed, run tests, then run `uv run python demo.py` and open Streamlit. Run the two-question evaluation before the full benchmark. Check that actual query evidence is returned for the dependency scenario, that the glossary classification is correct, and that the same answer model receives the four different contexts.
