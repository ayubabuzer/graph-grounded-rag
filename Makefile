.PHONY: help install neo4j-up neo4j-wait seed demo review test app clean

help:
	@echo "Enterprise Knowledge Layer - common tasks"
	@echo "  make install     Install Python dependencies"
	@echo "  make neo4j-up    Start a local Neo4j via docker compose"
	@echo "  make seed        Translate the CSV dataset into the Neo4j graph (ETL)"
	@echo "  make demo        Run the terminal demo"
	@echo "  make review      Historical no-context comparison (writes JSON)"
	@echo "  make test        Run the test suite (auto-skips without credentials)"
	@echo "  make evaluate    Run fixed four-strategy benchmark"
	@echo "  make app         Launch the Streamlit UI"

install:
	uv sync

neo4j-up:
	docker compose up -d

neo4j-wait:
	@uv run python -c "import socket,sys; s=socket.socket(); s.settimeout(2); \
r=s.connect_ex(('127.0.0.1',7687)); s.close(); sys.exit(0 if r==0 else 1)" \
	|| (echo "Neo4j is not reachable on localhost:7687."; \
	    echo "  1. Start it:  make neo4j-up"; \
	    echo "  2. Wait ~15-20s on first boot, then re-run:  make seed"; \
	    exit 1)

seed: neo4j-wait
	uv run python -m ingestion.generate_graph

demo:
	uv run python demo.py

review:
	uv run python -m evaluation.human_review

test:
	uv run python -m pytest -q

app:
	uv run streamlit run app/streamlit_app.py

clean:
	rm -rf **/.mplcache __pycache__ */__pycache__ */*/__pycache__

.PHONY: evaluate
evaluate:
	uv run python -m evaluation.evaluate
