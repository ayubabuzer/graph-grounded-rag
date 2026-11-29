# Enterprise Brain

### Beyond RAG — A Living Knowledge Layer for Enterprise AI

An exploration of how Knowledge Graphs can enable LLMs and AI applications to understand, explore, explain and adapt to  enterprise knowledge.

## The Motivation

Enterprises possess vast amounts of data, but business knowledge is often fragmented across databases, documents and applications.

While LLMs provide powerful language and reasoning capabilities, they do not inherently know how a specific enterprise operates, how its business objects are connected or what its internal terminology means.

What if, instead of embedding business knowledge independently into every AI application, we created a shared, connected representation of the enterprise?

This project explores that idea through an **Enterprise Brain** powered by a Knowledge Graph.

## The Idea

A Knowledge Graph brings together:

- **Business objects** — the entities that make up an enterprise.
- **Relationships** — how those entities interact and depend on one another.
- **Business semantics** — organisation-specific definitions and meaning.
- **Enterprise facts** — structured knowledge that AI applications can retrieve and interpret.

By separating enterprise knowledge from the underlying AI model, we can update business knowledge independently and provide relevant context to LLMs at inference time, without retraining the model.

## What This Project Demonstrates

| Capability | Description |
|---|---|
| **Understand** | Generate an AI-powered introduction to the business using knowledge stored in the graph. |
| **Explore** | Interactively discover business objects, properties and relationships. |
| **Explain** | Ask natural language questions and inspect the graph evidence supporting the answers. |
| **Adapt** | Modify a business relationship and observe how subsequent AI answers reflect the updated knowledge. |

## A Living Knowledge Graph

One of the central demonstrations in this project is the ability to change enterprise knowledge without changing the AI model.

Ask a business question, inspect the supporting relationships, modify a connection in the graph and ask the same question again.

The model remains unchanged. The enterprise knowledge evolves.

## Beyond Question Answering

The broader potential of this architectural approach extends to:

- Knowledge-powered AI agents.
- Enterprise knowledge sharing and reuse.
- Business dependency and impact analysis.
- Reusable graph models and synthetic data generation.
- Graph data science and relationship discovery.
- Explainable enterprise AI.

These are potential extensions of the architecture rather than features implemented in this demonstration.

## Technology Stack

- **Neo4j** — connected enterprise knowledge.
- **OpenAI** — natural language interpretation and generation.
- **Streamlit** — interactive demonstration.
- **Python & uv** — simple, reproducible development.
- **Docker** — local graph database environment.

## About This Project

Enterprise Brain is a lightweight, open-source proof of concept using a fictional supply-chain business.

Its purpose is to demonstrate knowledge graphs as a living knowledge layer for enterprise AI, rather than establish that graph databases universally outperform alternative technologies.

The implementation intentionally remains small, accessible and reproducible.

### Prerequisites

- Git
- Docker and Docker Compose
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- OpenAI API key for AI-powered features

### 1. Clone the repository

```bash
git clone https://github.com/ayubabuzer/enterprise-brain.git
cd enterprise-brain
```

### 2. Install dependencies

```bash
uv sync --locked
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Add your `OPENAI_API_KEY` to `.env`.

The Knowledge Explorer can be used without an OpenAI API key.

### 4. Start Neo4j

```bash
docker compose up -d
```

Wait until Neo4j has finished starting.

### 5. Build the knowledge graph

```bash
uv run python -m ingestion.generate_graph
```

### 6. Launch Enterprise Brain

```bash
uv run python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The Neo4j Browser is available at http://localhost:7474.

### 7. Run tests

```bash
uv run python -m pytest -q -m "not live"
```

### Stop the application

Press `Ctrl+C` to stop Streamlit, then run:

```bash
docker compose stop
```

**Note:** This project uses fictional enterprise data and is intended as a local proof of concept. OpenAI API calls are billable. Never commit your API credentials or connect this demonstration to a production database.