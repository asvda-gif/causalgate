"""Export data/causalgate.rl + queries/*.cypher + CSVs into web/src/generated/bundle.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from causalgate.db import RelateStore

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "causalgate.rl"
QUERIES_DIR = ROOT / "queries"
OUT_PATH = ROOT / "web" / "src" / "generated" / "bundle.json"

# Clean hand-tuned 2D coordinates (viewBox 0 0 640 300) for crisp DAG visualization
NODE_POSITIONS: Dict[str, Dict[str, List[int]]] = {
    "hospital_berkson": {
        "age": [110, 65],
        "drug_treatment": [120, 215],
        "hospitalized": [330, 245],
        "disease_severity": [510, 80],
        "recovery_score": [530, 215],
    },
    "kidney_stones_simpson": {
        "stone_size": [320, 65],
        "treatment": [140, 220],
        "recovery": [500, 220],
    },
    "berkeley_admissions_simpson": {
        "gender": [120, 175],
        "department": [320, 75],
        "admitted": [520, 175],
    },
    "saas_churn_collider": {
        "plan_tier": [110, 65],
        "onboarding_coaching": [120, 215],
        "support_ticket": [330, 245],
        "product_friction": [510, 80],
        "annual_spend": [530, 215],
    },
    "ad_spend_mediator": {
        "seasonality": [320, 60],
        "ad_spend": [120, 215],
        "website_clicks": [320, 165],
        "revenue": [520, 215],
    },
    "smoking_frontdoor": {
        "genotype": [320, 55],
        "smoking": [120, 215],
        "tar_deposits": [320, 215],
        "lung_cancer_risk": [520, 215],
    },
    "mbias_true_negative": {
        "u1": [130, 65],
        "u2": [510, 65],
        "m_collider": [320, 145],
        "treatment": [130, 240],
        "outcome": [510, 240],
    },
    "butterfly_bias": {
        "u1": [130, 60],
        "u2": [510, 60],
        "center_m": [320, 145],
        "treatment": [130, 245],
        "outcome": [510, 245],
    },
    "descendant_collider": {
        "treatment": [110, 145],
        "hospitalized": [310, 145],
        "discharge_bill": [310, 255],
        "severity": [500, 65],
        "outcome": [530, 200],
    },
    "draft_lottery_iv": {
        "region": [310, 55],
        "draft_lottery": [100, 170],
        "military_service": [280, 225],
        "unobserved_ability": [440, 110],
        "earnings": [540, 225],
    },
}


def export_bundle() -> None:
    queries: Dict[str, str] = {}
    for q_file in sorted(QUERIES_DIR.glob("*.cypher")):
        queries[q_file.stem] = q_file.read_text(encoding="utf-8").strip()

    with RelateStore(DB_PATH, read_only=True) as store:
        datasets = store.query(
            """
            MATCH (d:Dataset)
            RETURN d.id AS id, d.title AS title, d.archetype AS archetype,
                   d.description AS description, d.verification_status AS verification_status,
                   d.csv_file AS csv_file, d.true_effect AS true_effect,
                   d.default_treatment AS default_treatment, d.default_outcome AS default_outcome
            ORDER BY d.id
            """
        )

        enriched: List[Dict[str, Any]] = []
        for ds in datasets:
            ds_id = ds["id"]
            vars_rows = store.query(
                """
                MATCH (v:Variable {dataset_id: $ds})
                RETURN v.uid AS uid, v.name AS name, v.observed AS observed,
                       coalesce(v.role, 'covariate') AS role
                ORDER BY v.name
                """,
                {"ds": ds_id},
            )
            edge_rows = store.query(
                """
                MATCH (a:Variable {dataset_id: $ds})-[:CAUSES]->(b:Variable {dataset_id: $ds})
                RETURN a.name AS src, b.name AS dst
                ORDER BY src, dst
                """,
                {"ds": ds_id},
            )
            audit_rows = store.query(
                """
                MATCH (d:Dataset {id: $ds})-[:HAS_AUDIT]->(ar:AuditRecord)-[:AUDITS]->(ap:AnalysisPlan)
                OPTIONAL MATCH (ap)-[:CONTROLS_FOR]->(c:Variable)
                RETURN ar.id AS audit_id, ar.script_path AS script_path,
                       ar.commit_sha AS commit_sha, ar.status AS status,
                       ar.computed_effect AS computed_effect,
                       ap.treatment AS treatment, ap.outcome AS outcome,
                       collect(DISTINCT c.name) AS controls
                ORDER BY ar.id
                """,
                {"ds": ds_id},
            )

            pos_map = NODE_POSITIONS.get(ds_id, {})
            for idx, v in enumerate(vars_rows):
                xy = pos_map.get(v["name"], [100 + (idx % 3) * 200, 80 + (idx // 3) * 120])
                v["x"] = xy[0]
                v["y"] = xy[1]

            # Compact columnar data (up to 1,500 rows per CSV) for instant live OLS & falsification in browser
            csv_data: Dict[str, List[float]] | None = None
            csv_rel = ds.get("csv_file") or ""
            if csv_rel and (ROOT / csv_rel).is_file():
                df = pd.read_csv(ROOT / csv_rel)
                if len(df) > 1500:
                    df = df.sample(n=1500, random_state=42)
                csv_data = {
                    col: [round(float(x), 4) for x in df[col].tolist()]
                    for col in df.columns
                }

            enriched.append(
                {
                    **ds,
                    "variables": vars_rows,
                    "edges": [[e["src"], e["dst"]] for e in edge_rows],
                    "audits": audit_rows,
                    "csv_data": csv_data,
                }
            )

    # Order hospital_berkson and saas_churn_collider first for instant demo impact
    priority = [
        "hospital_berkson",
        "saas_churn_collider",
        "ad_spend_mediator",
        "kidney_stones_simpson",
        "smoking_frontdoor",
        "butterfly_bias",
        "mbias_true_negative",
        "descendant_collider",
        "draft_lottery_iv",
        "berkeley_admissions_simpson",
    ]
    enriched.sort(key=lambda d: priority.index(d["id"]) if d["id"] in priority else 99)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"queries": queries, "datasets": enriched}, separators=(",", ":")),
        encoding="utf-8",
    )
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"Exported {OUT_PATH} ({size_kb:.1f} KB, {len(queries)} shared Cypher files, {len(enriched)} DAGs).")


if __name__ == "__main__":
    export_bundle()