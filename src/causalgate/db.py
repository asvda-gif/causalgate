"""Thread-serialized Relate database wrapper with safe ACID rollback transactions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar
import relate

T = TypeVar("T")


def _row_to_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    return dict(row)


def run_query(
    conn: Any,
    cypher: str,
    params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Execute a Cypher query on an already-owned Relate connection."""
    cursor = conn.execute(cypher, params or {})
    rows = cursor.fetchall()
    return [_row_to_dict(r) for r in rows]


class RelateStore:
    """Owns a single thread-affine Relate connection on a dedicated worker thread.

    Relate connections belong to the OS thread that opened them and enforce a
    single writer per store. Dispatching all operations through a 1-worker
    executor prevents thread-affinity errors and concurrent write collisions.
    """

    def __init__(self, database: str | Path = ":memory:", read_only: bool = False):
        self.database = str(database)
        self.read_only = read_only
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relate-db")
        self._conn = self._executor.submit(
            relate.connect, self.database, read_only=self.read_only
        ).result()

    def run(self, fn: Callable[[Any], T]) -> T:
        """Run a callable on the DB worker thread with direct connection access."""
        return self._executor.submit(fn, self._conn).result()

    def query(
        self,
        cypher: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Execute a single statement on the DB worker thread."""
        return self.run(lambda conn: run_query(conn, cypher, params))

    def run_in_commit_tx(self, fn: Callable[[Any], T]) -> T:
        """Execute `fn(conn)` inside an explicit ACID transaction and commit."""

        def _wrapped(conn: Any) -> T:
            conn.autocommit = False
            try:
                result = fn(conn)
                conn.commit()
                return result
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                conn.autocommit = True

        return self.run(_wrapped)

    def run_in_rollback_tx(self, fn: Callable[[Any], T]) -> T:
        """Execute `fn(conn)` inside an explicit ACID transaction and ALWAYS roll back.

        Used for counterfactual confounder injection, edge-direction reversal,
        and uncommitted Decision Blast Radius previews without mutating disk state.
        """

        def _wrapped(conn: Any) -> T:
            conn.autocommit = False
            try:
                return fn(conn)
            finally:
                try:
                    conn.rollback()
                except Exception:
                    pass
                conn.autocommit = True

        return self.run(_wrapped)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._executor.submit(self._conn.close).result()
            finally:
                self._conn = None
                self._executor.shutdown(wait=True)

    def __enter__(self) -> "RelateStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()