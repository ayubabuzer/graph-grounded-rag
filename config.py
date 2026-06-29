"""Central configuration.

The project uses LangChain's GraphCypherQAChain over a live Neo4j database with an
OpenAI chat model. Both backends are required; the four settings below come from
the environment (or a local .env file).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "evaluation" / "results"


def _load_dotenv() -> None:
    """Minimal .env loader (no third-party dependency required)."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # Strip matching surrounding quotes (e.g. OPENAI_API_KEY="sk-...").
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    openai_api_key: str
    llm_model: str

    @property
    def configured(self) -> bool:
        return all((self.neo4j_uri, self.neo4j_user, self.neo4j_password,
                    self.openai_api_key))

    def require(self) -> "Settings":
        """Fail fast with a clear message if anything required is missing."""
        missing = [name for name, value in {
            "NEO4J_URI": self.neo4j_uri,
            "NEO4J_USER": self.neo4j_user,
            "NEO4J_PASSWORD": self.neo4j_password,
            "OPENAI_API_KEY": self.openai_api_key,
        }.items() if not value]
        if missing:
            raise RuntimeError(
                "Missing required configuration: " + ", ".join(missing)
                + ". Copy .env.example to .env and fill these in (see README)."
            )
        return self


def get_settings() -> Settings:
    return Settings(
        neo4j_uri=os.environ.get("NEO4J_URI", ""),
        neo4j_user=os.environ.get("NEO4J_USER", ""),
        neo4j_password=os.environ.get("NEO4J_PASSWORD", ""),
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        llm_model=os.environ.get("GRAPH_GROUNDED_RAG_LLM_MODEL", "gpt-4o"),
    )
