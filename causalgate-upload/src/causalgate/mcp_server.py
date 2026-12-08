"""CausalGate 6-Tool Custom FastMCP Server embedding Relate by Neo4j."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP

from .db import RelateStore
from .engine import CausalEngine
from .interceptor import audit_analysis_code as _audit_code
from .registry import log_audit_record, register_causal_graph as _register_graph

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "causalgate.rl"

mcp = FastMCP(
    "CausalGate",
    instructions=(
        "Causal-Inference Firewall for AI Data Agents backed by embedded Relate by Neo4j. "
        "Always call discover_causal_context and audit_analysis_code BEFORE running regressions "
        "or reporting causal conclusions."
    ),
)

_store: Optional[RelateStore] = None
_engine: Optional[CausalEngine] = None


def get_engine() -> CausalEngine:
    global _store, _engine
    if _engine is None:
        db_path = Path(os.environ.get("CAUSALGATE_DB", str(DEFAULT_DB)))
        _store = RelateStore(db_path)
        _engine = CausalEngine(_store)
    return _engine


@mcp.tool()
def discover_causal_context(query: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Search registered causal graphs using Relate's native Cypher 25 FULLTEXT SEARCH."""
    return get_engine().discover_causal_context(query, limit=limit)


@mcp.tool()
def audit_analysis_code(
    code: str,
    dataset_id: str,
    language: str = "auto",
    treatment: str = "",
    outcome: str = "",
    script_path: str = "",
    log_audit: bool = False,
) -> Dict[str, Any]:
    """Parse Python or SQL analysis code (including WHERE/row filters, .drop(), INNER JOIN),
    block collider/mediator bias while allowing valid pre-treatment CATE filters, and return
    exact rewritten code plus Cypher witness paths.
    """
    engine = get_engine()
    result = _audit_code(
        engine=engine,
        code=code,
        dataset_id=dataset_id,
        language=language,
        treatment=treatment,
        outcome=outcome,
    )
    if log_audit:
        emp = result.get("empirical_comparison") or {}
        prop = emp.get("proposed_code_estimate") or {}
        est_val = prop.get("estimate", 0.0) if isinstance(prop, dict) else 0.0
        logged = log_audit_record(
            engine=engine,
            dataset_id=dataset_id,
            script_path=script_path or "agent_analysis.py",
            status="APPROVED" if result["status"] == "ALLOWED" else "BLOCKED",
            treatment=result["treatment"],
            outcome=result["outcome"],
            controls=result["verdict"]["proposed_controls"],
            computed_effect=est_val,
        )
        result["logged_audit"] = logged
    return result


@mcp.tool()
def verify_adjustment_set(
    dataset_id: str,
    treatment: str,
    outcome: str,
    controls: List[str],
) -> Dict[str, Any]:
    """Verify whether `controls` is a valid backdoor adjustment set via Relate Cypher,
    returning minimal valid controls or Front-Door / Conditional IV fallbacks.
    """
    return get_engine().verify_adjustment_set(
        dataset_id=dataset_id,
        treatment=treatment,
        outcome=outcome,
        controls=controls,
    ).to_dict()


@mcp.tool()
def stress_test_dag(
    dataset_id: str,
    treatment: str,
    outcome: str,
    controls: List[str],
) -> Dict[str, Any]:
    """Inject candidate unobserved confounders and reverse edges inside ACID rollback
    transactions to compute the DAG's Fragility Score without mutating disk state.
    """
    return get_engine().stress_test_dag(
        dataset_id=dataset_id,
        treatment=treatment,
        outcome=outcome,
        controls=controls,
    )


@mcp.tool()
def register_causal_graph(
    dataset_id: str,
    title: str,
    variables: List[Dict[str, Any]],
    edges: List[List[str]],
    default_treatment: str = "",
    default_outcome: str = "",
    description: str = "",
    temporal_order: Optional[Dict[str, int]] = None,
    csv_path: str = "",
    reject_if_falsified: bool = True,
) -> Dict[str, Any]:
    """Register a proprietary causal DAG into Relate after acyclicity, temporal sanity,
    and empirical Holm-Bonferroni conditional-independence falsification against CSV data.
    """
    edge_tuples = [(e[0], e[1]) for e in edges]
    return _register_graph(
        engine=get_engine(),
        dataset_id=dataset_id,
        title=title,
        variables=variables,
        edges=edge_tuples,
        default_treatment=default_treatment,
        default_outcome=default_outcome,
        description=description,
        temporal_order=temporal_order,
        csv_path=csv_path,
        reject_if_falsified=reject_if_falsified,
    )


@mcp.tool()
def stage_dag_revision(
    dataset_id: str,
    add_edges: Optional[List[List[str]]] = None,
    remove_edges: Optional[List[List[str]]] = None,
    commit: bool = False,
) -> Dict[str, Any]:
    """Stage causal edge updates inside a Relate transaction and compute the Decision Blast
    Radius—reporting which historical :AuditRecord analyses break before committing.
    """
    adds = [(e[0], e[1]) for e in (add_edges or [])]
    rems = [(e[0], e[1]) for e in (remove_edges or [])]
    return get_engine().stage_dag_revision(
        dataset_id=dataset_id,
        add_edges=adds,
        remove_edges=rems,
        commit=commit,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")