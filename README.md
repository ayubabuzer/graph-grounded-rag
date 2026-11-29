## Getting Started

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