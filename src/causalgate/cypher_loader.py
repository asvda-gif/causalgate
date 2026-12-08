"""Loads shared Cypher queries from queries/*.cypher (single source of truth)."""

from functools import lru_cache
from pathlib import Path

QUERIES_DIR = Path(__file__).resolve().parents[2] / "queries"


@lru_cache(maxsize=64)
def load_query(name: str) -> str:
    """Return the raw Cypher text for `queries/<name>.cypher`."""
    filename = name if name.endswith(".cypher") else f"{name}.cypher"
    path = QUERIES_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Shared Cypher query not found: {path}")
    return path.read_text(encoding="utf-8").strip()