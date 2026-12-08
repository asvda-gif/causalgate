"""Transactional DAG registration with empirical falsification and AuditRecord logging."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from .db import run_query
from .engine import CausalEngine
from .stats import falsify_dag_against_data


def _has_cycle(nodes: Sequence[str], edges: Sequence[Tuple[str, str]]) -> bool:
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for s, d in edges:
        adj.setdefault(s, []).append(d)
    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(u: str) -> bool:
        state[u] = 1
        for v in adj.get(u, []):
            if state.get(v, 0) == 1:
                return True
            if state.get(v, 0) == 0 and dfs(v):
                return True
        state[u] = 2
        return False

    return any(state.get(n, 0) == 0 and dfs(n) for n in nodes)


def register_causal_graph(
    engine: CausalEngine,
    dataset_id: str,
    title: str,
    variables: Sequence[Dict[str, Any]],
    edges: Sequence[Tuple[str, str]],
    default_treatment: str = "",
    default_outcome: str = "",
    description: str = "",
    temporal_order: Optional[Dict[str, int]] = None,
    csv_path: str = "",
    reject_if_falsified: bool = True,
    alpha: float = 0.01,
    min_effect_size: float = 0.08,
) -> Dict[str, Any]:
    """Register a custom causal DAG into Relate after acyclicity, temporal, and empirical checks."""
    var_names = [v["name"] for v in variables]
    var_set = set(var_names)

    for src, dst in edges:
        if src not in var_set or dst not in var_set:
            raise ValueError(f"Edge ({src} -> {dst}) references undeclared variable.")

    if _has_cycle(var_names, edges):
        return {
            "registered": False,
            "status": "REJECTED_CYCLE",
            "reason": "Proposed graph contains a directed cycle and is not a valid DAG.",
        }

    # Optional temporal sanity check (no arrow may go backward in time)
    temporal_violations: List[str] = []
    if temporal_order:
        for src, dst in edges:
            if src in temporal_order and dst in temporal_order:
                if temporal_order[src] > temporal_order[dst]:
                    temporal_violations.append(
                        f"{src} (t={temporal_order[src]}) -> {dst} (t={temporal_order[dst]})"
                    )
    if temporal_violations:
        return {
            "registered": False,
            "status": "REJECTED_TEMPORAL_VIOLATION",
            "reason": f"Edges run backward in time: {temporal_violations}",
        }

    def _insert_graph(conn: Any, ds_key: str, verification_status: str) -> None:
        run_query(
            conn,
            "MATCH (v:Variable {dataset_id: $ds}) DETACH DELETE v",
            {"ds": ds_key},
        )
        run_query(
            conn,
            "MATCH (d:Dataset {id: $ds}) DETACH DELETE d",
            {"ds": ds_key},
        )
        run_query(
            conn,
            """
            CREATE (:Dataset {
                id: $id,
                title: $title,
                archetype: 'user_registered',
                description: $description,
                verification_status: $status,
                csv_file: $csv_file,
                true_effect: 0.0,
                default_treatment: $trt,
                default_outcome: $out
            })
            """,
            {
                "id": ds_key,
                "title": title,
                "description": description or title,
                "status": verification_status,
                "csv_file": csv_path,
                "trt": default_treatment,
                "out": default_outcome,
            },
        )
        run_query(
            conn,
            """
            UNWIND $vars AS v
            MATCH (d:Dataset {id: $ds})
            CREATE (node:Variable {
                uid: v.uid,
                dataset_id: $ds,
                name: v.name,
                observed: v.observed,
                is_latent: v.is_latent,
                role: v.role
            })
            CREATE (d)-[:CONTAINS]->(node)
            """,
            {
                "ds": ds_key,
                "vars": [
                    {
                        "uid": f"{ds_key}:{v['name']}",
                        "name": v["name"],
                        "observed": bool(v.get("observed", True)),
                        "is_latent": not bool(v.get("observed", True)),
                        "role": v.get("role", "covariate"),
                    }
                    for v in variables
                ],
            },
        )
        if edges:
            run_query(
                conn,
                """
                UNWIND $edges AS e
                MATCH (a:Variable {uid: e.s}), (b:Variable {uid: e.d})
                CREATE (a)-[:CAUSES]->(b)
                """,
                {
                    "edges": [
                        {"s": f"{ds_key}:{s}", "d": f"{ds_key}:{d}"} for s, d in edges
                    ]
                },
            )

    # Step 1: If CSV provided, stage DAG in a ROLLBACK transaction to enumerate implied independencies
    falsification_report = None
    verification_status = "agent_proposed_unverified"

    if csv_path and Path(csv_path).is_file():
        staging_id = f"__stage_{uuid.uuid4().hex[:8]}"

        def _stage_and_enumerate(conn: Any) -> Dict[str, Any]:
            _insert_graph(conn, staging_id, "staging")
            return engine.enumerate_testable_independencies(staging_id, _conn=conn)

        indep = engine.store.run_in_rollback_tx(_stage_and_enumerate)
        falsification_report = falsify_dag_against_data(
            claims=indep["testable_claims"],
            untestable_pairs=indep["untestable_due_to_latents"],
            csv_path=csv_path,
            alpha=alpha,
            min_effect_size=min_effect_size,
        )
        if falsification_report["falsified"]:
            if reject_if_falsified:
                return {
                    "registered": False,
                    "dataset_id": dataset_id,
                    "status": "REJECTED_FALSIFIED_BY_DATA",
                    "reason": (
                        f"Proposed DAG violated {falsification_report['violations_count']} of "
                        f"{falsification_report['claims_tested']} Holm-Bonferroni testable "
                        "conditional independencies. Missing causal edge or unmeasured confounder detected."
                    ),
                    "falsification_report": falsification_report,
                }
            verification_status = "falsified_override"
        else:
            verification_status = falsification_report["status"]

    # Step 2: Persist the verified/proposed DAG cleanly in one ACID commit transaction
    engine.store.run_in_commit_tx(
        lambda conn: _insert_graph(conn, dataset_id, verification_status)
    )

    return {
        "registered": True,
        "dataset_id": dataset_id,
        "status": "REGISTERED",
        "verification_status": verification_status,
        "variables_count": len(variables),
        "edges_count": len(edges),
        "falsification_report": falsification_report,
    }


def log_audit_record(
    engine: CausalEngine,
    dataset_id: str,
    script_path: str,
    status: str,
    treatment: str,
    outcome: str,
    controls: Sequence[str],
    computed_effect: float = 0.0,
    commit_sha: str = "working-tree",
) -> Dict[str, Any]:
    """Persist an (:AuditRecord)-[:AUDITS]->(:AnalysisPlan) entry into data/causalgate.rl."""
    audit_id = f"audit_{uuid.uuid4().hex[:8]}"
    plan_id = f"plan_{audit_id}"
    timestamp = datetime.now(timezone.utc).isoformat()

    def _write(conn: Any) -> None:
        run_query(
            conn,
            """
            MATCH (d:Dataset {id: $ds})
            CREATE (ar:AuditRecord {
                id: $audit_id,
                dataset_id: $ds,
                script_path: $script_path,
                commit_sha: $commit_sha,
                status: $status,
                computed_effect: $computed_effect,
                created_at: $ts
            })
            CREATE (ap:AnalysisPlan {
                id: $plan_id,
                dataset_id: $ds,
                treatment: $trt,
                outcome: $out
            })
            CREATE (d)-[:HAS_AUDIT]->(ar)-[:AUDITS]->(ap)
            """,
            {
                "ds": dataset_id,
                "audit_id": audit_id,
                "plan_id": plan_id,
                "script_path": script_path or "interactive_agent_session.py",
                "commit_sha": commit_sha,
                "status": status,
                "computed_effect": float(computed_effect),
                "ts": timestamp,
                "trt": treatment,
                "out": outcome,
            },
        )
        if controls:
            run_query(
                conn,
                """
                MATCH (ap:AnalysisPlan {id: $plan_id})
                UNWIND $c_uids AS c_uid
                MATCH (v:Variable {uid: c_uid})
                CREATE (ap)-[:CONTROLS_FOR]->(v)
                """,
                {
                    "plan_id": plan_id,
                    "c_uids": [f"{dataset_id}:{c}" for c in controls],
                },
            )

    engine.store.run_in_commit_tx(_write)
    return {"audit_id": audit_id, "dataset_id": dataset_id, "status": status}