.PHONY: install db seed app test
install:
	uv sync
db:
	docker compose up -d
seed:
	uv run python -m ingestion.generate_graph
app:
	uv run python -m streamlit run app.py
test:
	uv run python -m pytest -q -m 'not live'
