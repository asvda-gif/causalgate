"""Build data/causalgate.rl and verifiable CSV datasets in data/csv/."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from causalgate.db import RelateStore, run_query
from causalgate.engine import CausalEngine

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CSV_DIR = DATA_DIR / "csv"
DB_PATH = DATA_DIR / "causalgate.rl"


def _build_csv_datasets() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. hospital_berkson (Known SCM: True ATE = +4.0; effective drug lowers hospitalization,
    #    so filtering hospitalized==1 selects only the sickest treated patients & flips negative!)
    n = 3000
    age = rng.normal(55, 14, n)
    disease_severity = rng.normal(0, 1.5, n)
    p_treat = 1.0 / (1.0 + np.exp(-(0.03 * (age - 55))))
    drug_treatment = rng.binomial(1, p_treat)
    hosp_logit = -0.5 - 4.0 * drug_treatment + 2.8 * disease_severity + rng.normal(0, 0.4, n)
    hospitalized = (hosp_logit > 0).astype(int)
    recovery_score = (
        70.0
        + 4.0 * drug_treatment
        - 6.5 * disease_severity
        - 0.15 * (age - 55)
        + rng.normal(0, 2.0, n)
    )
    pd.DataFrame(
        {
            "age": np.round(age, 2),
            "drug_treatment": drug_treatment,
            "hospitalized": hospitalized,
            "recovery_score": np.round(recovery_score, 3),
        }
    ).to_csv(CSV_DIR / "hospital_berkson.csv", index=False)

    # 2. kidney_stones_simpson (Exact published Charig et al. 1986 BMJ counts, N=700)
    # treatment=0: Open surgery (A), treatment=1: Percutaneous nephrolithotomy (B)
    # stone_size=0: Small (<2cm), stone_size=1: Large (>=2cm)
    ks_rows: List[Dict[str, int]] = []
    charig_counts = [
        (0, 0, 81, 87),   # Small, A: 93.1%
        (0, 1, 234, 270), # Small, B: 86.7%
        (1, 0, 192, 263), # Large, A: 73.0%
        (1, 1, 55, 80),   # Large, B: 68.8%
    ]
    for size_val, trt_val, succ, tot in charig_counts:
        for i in range(tot):
            ks_rows.append(
                {
                    "stone_size": size_val,
                    "treatment": trt_val,
                    "recovery": 1 if i < succ else 0,
                }
            )
    pd.DataFrame(ks_rows).to_csv(CSV_DIR / "kidney_stones_simpson.csv", index=False)

    # 3. berkeley_admissions_simpson (Exact published Bickel et al. 1975 Science counts, N=4526)
    # gender=1: Female, gender=0: Male; dept: 0..5 (A..F)
    berkeley_counts = [
        (0, 825, 512, 108, 89),
        (1, 560, 353, 25, 17),
        (2, 325, 120, 593, 202),
        (3, 417, 138, 375, 131),
        (4, 191, 53, 393, 94),
        (5, 373, 22, 341, 24),
    ]
    bk_rows: List[Dict[str, int]] = []
    for dept, m_app, m_adm, f_app, f_adm in berkeley_counts:
        for i in range(m_app):
            bk_rows.append({"gender": 0, "department": dept, "admitted": 1 if i < m_adm else 0})
        for i in range(f_app):
            bk_rows.append({"gender": 1, "department": dept, "admitted": 1 if i < f_adm else 0})
    pd.DataFrame(bk_rows).to_csv(CSV_DIR / "berkeley_admissions_simpson.csv", index=False)

    # 4. saas_churn_collider (Known SCM: True ATE = +320.0; coaching reduces support tickets,
    #    so filtering WHERE support_ticket = 1 selects high-friction coached users & flips negative!)
    n_saas = 3000
    plan_tier = rng.integers(1, 4, n_saas)
    product_friction = rng.normal(0, 1.5, n_saas)
    p_coach = 1.0 / (1.0 + np.exp(-(0.5 * (plan_tier - 2))))
    onboarding_coaching = rng.binomial(1, p_coach)
    ticket_logit = -0.5 - 3.8 * onboarding_coaching + 2.8 * product_friction + rng.normal(0, 0.4, n_saas)
    support_ticket = (ticket_logit > 0).astype(int)
    annual_spend = (
        1200.0
        + 320.0 * onboarding_coaching
        - 550.0 * product_friction
        + 250.0 * plan_tier
        + rng.normal(0, 90.0, n_saas)
    )
    pd.DataFrame(
        {
            "plan_tier": plan_tier,
            "onboarding_coaching": onboarding_coaching,
            "support_ticket": support_ticket,
            "annual_spend": np.round(annual_spend, 2),
        }
    ).to_csv(CSV_DIR / "saas_churn_collider.csv", index=False)

    # 5. ad_spend_mediator (Known SCM: True Total Effect = +2.50; controlling website_clicks biases down to +0.30)
    n_ad = 2000
    seasonality = rng.normal(0, 1.0, n_ad)
    ad_spend = 50.0 + 12.0 * seasonality + rng.normal(0, 8.0, n_ad)
    website_clicks = 10.0 + 1.1 * ad_spend + rng.normal(0, 4.0, n_ad)
    revenue = 100.0 + 0.3 * ad_spend + 2.0 * website_clicks + 25.0 * seasonality + rng.normal(0, 10.0, n_ad)
    pd.DataFrame(
        {
            "seasonality": np.round(seasonality, 3),
            "ad_spend": np.round(ad_spend, 2),
            "website_clicks": np.round(website_clicks, 2),
            "revenue": np.round(revenue, 2),
        }
    ).to_csv(CSV_DIR / "ad_spend_mediator.csv", index=False)

    # 6. smoking_frontdoor (Known SCM: True ATE = +3.0 via tar_deposits; naive OLS confounded by genotype)
    n_sm = 2500
    genotype = rng.normal(0, 1.2, n_sm)
    smoking = 2.0 + 1.5 * genotype + rng.normal(0, 0.8, n_sm)
    tar_deposits = 1.5 * smoking + rng.normal(0, 0.6, n_sm)
    lung_cancer_risk = 5.0 + 2.0 * tar_deposits - 3.5 * genotype + rng.normal(0, 1.0, n_sm)
    pd.DataFrame(
        {
            "smoking": np.round(smoking, 3),
            "tar_deposits": np.round(tar_deposits, 3),
            "lung_cancer_risk": np.round(lung_cancer_risk, 3),
        }
    ).to_csv(CSV_DIR / "smoking_frontdoor.csv", index=False)


DATASETS: List[Dict[str, Any]] = [
    {
        "id": "hospital_berkson",
        "title": "Hospitalization Berkson Collider Trap (Clinical Drug Trial)",
        "archetype": "berkson_collider",
        "description": "Filtering or adjusting for hospitalized opens a collider path between drug_treatment and latent disease_severity, flipping a lifesaving +4.0 effect negative.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/hospital_berkson.csv",
        "true_effect": 4.0,
        "default_treatment": "drug_treatment",
        "default_outcome": "recovery_score",
        "variables": [
            {"name": "age", "observed": True, "role": "confounder"},
            {"name": "drug_treatment", "observed": True, "role": "treatment"},
            {"name": "hospitalized", "observed": True, "role": "collider"},
            {"name": "disease_severity", "observed": False, "role": "latent_confounder"},
            {"name": "recovery_score", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("age", "drug_treatment"),
            ("age", "recovery_score"),
            ("drug_treatment", "hospitalized"),
            ("disease_severity", "hospitalized"),
            ("disease_severity", "recovery_score"),
            ("drug_treatment", "recovery_score"),
        ],
    },
    {
        "id": "kidney_stones_simpson",
        "title": "Kidney Stone Treatment Simpson's Paradox (Charig et al. 1986 BMJ)",
        "archetype": "simpsons_paradox",
        "description": "Real 700-patient BMJ clinical dataset where stone_size confounds treatment selection, reversing overall vs. stratified efficacy.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/kidney_stones_simpson.csv",
        "true_effect": -0.055,
        "default_treatment": "treatment",
        "default_outcome": "recovery",
        "variables": [
            {"name": "stone_size", "observed": True, "role": "confounder"},
            {"name": "treatment", "observed": True, "role": "treatment"},
            {"name": "recovery", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("stone_size", "treatment"),
            ("stone_size", "recovery"),
            ("treatment", "recovery"),
        ],
    },
    {
        "id": "berkeley_admissions_simpson",
        "title": "UC Berkeley Graduate Admissions (Bickel et al. 1975 Science)",
        "archetype": "mediator_vs_confounder",
        "description": "Real 4,526-applicant dataset separating total gender disparity from direct departmental admission effects.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/berkeley_admissions_simpson.csv",
        "true_effect": 0.0,
        "default_treatment": "gender",
        "default_outcome": "admitted",
        "variables": [
            {"name": "gender", "observed": True, "role": "treatment"},
            {"name": "department", "observed": True, "role": "mediator"},
            {"name": "admitted", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("gender", "department"),
            ("department", "admitted"),
            ("gender", "admitted"),
        ],
    },
    {
        "id": "saas_churn_collider",
        "title": "SaaS Onboarding Coaching & Support Ticket Collider",
        "archetype": "selection_collider",
        "description": "Filtering rows WHERE support_ticket = 1 or adjusting for support_ticket induces Berkson bias via latent product_friction, making profitable coaching look harmful.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/saas_churn_collider.csv",
        "true_effect": 320.0,
        "default_treatment": "onboarding_coaching",
        "default_outcome": "annual_spend",
        "variables": [
            {"name": "plan_tier", "observed": True, "role": "confounder"},
            {"name": "onboarding_coaching", "observed": True, "role": "treatment"},
            {"name": "support_ticket", "observed": True, "role": "collider"},
            {"name": "product_friction", "observed": False, "role": "latent_confounder"},
            {"name": "annual_spend", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("plan_tier", "onboarding_coaching"),
            ("plan_tier", "annual_spend"),
            ("onboarding_coaching", "support_ticket"),
            ("product_friction", "support_ticket"),
            ("product_friction", "annual_spend"),
            ("onboarding_coaching", "annual_spend"),
        ],
    },
    {
        "id": "ad_spend_mediator",
        "title": "Marketing Attribution Post-Treatment Mediator Trap",
        "archetype": "post_treatment_mediator",
        "description": "Controlling for website_clicks blocks the causal mechanism from ad_spend to revenue, wiping out 88% of true marketing ROI.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/ad_spend_mediator.csv",
        "true_effect": 2.5,
        "default_treatment": "ad_spend",
        "default_outcome": "revenue",
        "variables": [
            {"name": "seasonality", "observed": True, "role": "confounder"},
            {"name": "ad_spend", "observed": True, "role": "treatment"},
            {"name": "website_clicks", "observed": True, "role": "mediator"},
            {"name": "revenue", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("seasonality", "ad_spend"),
            ("seasonality", "revenue"),
            ("ad_spend", "website_clicks"),
            ("website_clicks", "revenue"),
            ("ad_spend", "revenue"),
        ],
    },
    {
        "id": "smoking_frontdoor",
        "title": "Smoking & Tar Deposits Front-Door Identification (Pearl)",
        "archetype": "front_door",
        "description": "Unobserved genotype confounds smoking and lung_cancer_risk so backdoor fails, but tar_deposits satisfies all three Front-Door conditions.",
        "verification_status": "expert_verified",
        "csv_file": "data/csv/smoking_frontdoor.csv",
        "true_effect": 3.0,
        "default_treatment": "smoking",
        "default_outcome": "lung_cancer_risk",
        "variables": [
            {"name": "genotype", "observed": False, "role": "latent_confounder"},
            {"name": "smoking", "observed": True, "role": "treatment"},
            {"name": "tar_deposits", "observed": True, "role": "mediator"},
            {"name": "lung_cancer_risk", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("genotype", "smoking"),
            ("genotype", "lung_cancer_risk"),
            ("smoking", "tar_deposits"),
            ("tar_deposits", "lung_cancer_risk"),
        ],
    },
    {
        "id": "mbias_true_negative",
        "title": "M-Bias Pre-Treatment Collider (Empty Set Valid)",
        "archetype": "m_bias",
        "description": "Classic M-graph where empty set {} is valid, while conditioning on pre-treatment collider m_collider opens a spurious path through latent u1 and u2.",
        "verification_status": "expert_verified",
        "csv_file": "",
        "true_effect": 1.0,
        "default_treatment": "treatment",
        "default_outcome": "outcome",
        "variables": [
            {"name": "u1", "observed": False, "role": "latent_confounder"},
            {"name": "u2", "observed": False, "role": "latent_confounder"},
            {"name": "m_collider", "observed": True, "role": "collider"},
            {"name": "treatment", "observed": True, "role": "treatment"},
            {"name": "outcome", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("u1", "treatment"),
            ("u1", "m_collider"),
            ("u2", "m_collider"),
            ("u2", "outcome"),
            ("treatment", "outcome"),
        ],
    },
    {
        "id": "butterfly_bias",
        "title": "Butterfly Bias Dual Confounder-Collider Graph",
        "archetype": "butterfly_bias",
        "description": "Center node center_m is simultaneously a confounder and a collider; valid adjustment requires center_m PLUS either u1 or u2.",
        "verification_status": "expert_verified",
        "csv_file": "",
        "true_effect": 1.0,
        "default_treatment": "treatment",
        "default_outcome": "outcome",
        "variables": [
            {"name": "u1", "observed": True, "role": "confounder"},
            {"name": "u2", "observed": True, "role": "confounder"},
            {"name": "center_m", "observed": True, "role": "confounder_collider"},
            {"name": "treatment", "observed": True, "role": "treatment"},
            {"name": "outcome", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("u1", "treatment"),
            ("u1", "center_m"),
            ("u2", "center_m"),
            ("u2", "outcome"),
            ("center_m", "treatment"),
            ("center_m", "outcome"),
            ("treatment", "outcome"),
        ],
    },
    {
        "id": "descendant_collider",
        "title": "Descendant-of-Collider Opening Trap",
        "archetype": "descendant_of_collider",
        "description": "Conditioning on discharge_bill (child of collider hospitalized) indirectly opens the collider path between treatment and unobserved severity.",
        "verification_status": "expert_verified",
        "csv_file": "",
        "true_effect": 1.0,
        "default_treatment": "treatment",
        "default_outcome": "outcome",
        "variables": [
            {"name": "treatment", "observed": True, "role": "treatment"},
            {"name": "hospitalized", "observed": True, "role": "collider"},
            {"name": "discharge_bill", "observed": True, "role": "descendant_of_collider"},
            {"name": "severity", "observed": False, "role": "latent_confounder"},
            {"name": "outcome", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("treatment", "hospitalized"),
            ("severity", "hospitalized"),
            ("hospitalized", "discharge_bill"),
            ("severity", "outcome"),
            ("treatment", "outcome"),
        ],
    },
    {
        "id": "draft_lottery_iv",
        "title": "Military Service & Earnings Conditional Instrumental Variable",
        "archetype": "instrumental_variable",
        "description": "Latent ability confounds military_service and earnings; draft_lottery conditioned on region satisfies relevance, exclusion, and unconfoundedness.",
        "verification_status": "expert_verified",
        "csv_file": "",
        "true_effect": 1.0,
        "default_treatment": "military_service",
        "default_outcome": "earnings",
        "variables": [
            {"name": "region", "observed": True, "role": "confounder"},
            {"name": "draft_lottery", "observed": True, "role": "instrument"},
            {"name": "unobserved_ability", "observed": False, "role": "latent_confounder"},
            {"name": "military_service", "observed": True, "role": "treatment"},
            {"name": "earnings", "observed": True, "role": "outcome"},
        ],
        "edges": [
            ("region", "draft_lottery"),
            ("region", "earnings"),
            ("draft_lottery", "military_service"),
            ("unobserved_ability", "military_service"),
            ("unobserved_ability", "earnings"),
            ("military_service", "earnings"),
        ],
    },
]

HISTORICAL_AUDITS: List[Dict[str, Any]] = [
    {
        "audit_id": "audit_hosp_001",
        "dataset_id": "hospital_berkson",
        "script_path": "pipelines/clinical/triage_ate_q3.py",
        "commit_sha": "a91c4e2",
        "status": "APPROVED",
        "computed_effect": 3.97,
        "treatment": "drug_treatment",
        "outcome": "recovery_score",
        "controls": ["age"],
    },
    {
        "audit_id": "audit_hosp_002",
        "dataset_id": "hospital_berkson",
        "script_path": "pipelines/clinical/inpatient_cohort_report.sql",
        "commit_sha": "b34f811",
        "status": "BLOCKED",
        "computed_effect": -2.84,
        "treatment": "drug_treatment",
        "outcome": "recovery_score",
        "controls": ["age", "hospitalized"],
    },
    {
        "audit_id": "audit_saas_001",
        "dataset_id": "saas_churn_collider",
        "script_path": "analytics/growth/coaching_roi_v2.py",
        "commit_sha": "c72d904",
        "status": "APPROVED",
        "computed_effect": 318.40,
        "treatment": "onboarding_coaching",
        "outcome": "annual_spend",
        "controls": ["plan_tier"],
    },
    {
        "audit_id": "audit_ad_001",
        "dataset_id": "ad_spend_mediator",
        "script_path": "analytics/marketing/q4_roas_model.py",
        "commit_sha": "d18e220",
        "status": "APPROVED",
        "computed_effect": 2.49,
        "treatment": "ad_spend",
        "outcome": "revenue",
        "controls": ["seasonality"],
    },
]


def build_store() -> None:
    _build_csv_datasets()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    with RelateStore(DB_PATH) as store:
        def _seed(conn: Any) -> None:
            run_query(
                conn,
                """
                UNWIND $datasets AS ds
                CREATE (:Dataset {
                    id: ds.id,
                    title: ds.title,
                    archetype: ds.archetype,
                    description: ds.description,
                    verification_status: ds.verification_status,
                    csv_file: ds.csv_file,
                    true_effect: ds.true_effect,
                    default_treatment: ds.default_treatment,
                    default_outcome: ds.default_outcome
                })
                """,
                {
                    "datasets": [
                        {k: v for k, v in d.items() if k not in ("variables", "edges")}
                        for d in DATASETS
                    ]
                },
            )

            var_rows = []
            edge_rows = []
            for ds in DATASETS:
                ds_id = ds["id"]
                for v in ds["variables"]:
                    var_rows.append(
                        {
                            "uid": f"{ds_id}:{v['name']}",
                            "dataset_id": ds_id,
                            "name": v["name"],
                            "observed": v["observed"],
                            "is_latent": not v["observed"],
                            "role": v["role"],
                        }
                    )
                for src, dst in ds["edges"]:
                    edge_rows.append(
                        {
                            "src_uid": f"{ds_id}:{src}",
                            "dst_uid": f"{ds_id}:{dst}",
                        }
                    )

            run_query(
                conn,
                """
                UNWIND $vars AS v
                MATCH (d:Dataset {id: v.dataset_id})
                CREATE (node:Variable {
                    uid: v.uid,
                    dataset_id: v.dataset_id,
                    name: v.name,
                    observed: v.observed,
                    is_latent: v.is_latent,
                    role: v.role
                })
                CREATE (d)-[:CONTAINS]->(node)
                """,
                {"vars": var_rows},
            )

            run_query(
                conn,
                """
                UNWIND $edges AS e
                MATCH (a:Variable {uid: e.src_uid}), (b:Variable {uid: e.dst_uid})
                CREATE (a)-[:CAUSES]->(b)
                """,
                {"edges": edge_rows},
            )

            for audit in HISTORICAL_AUDITS:
                run_query(
                    conn,
                    """
                    MATCH (d:Dataset {id: $dataset_id})
                    CREATE (ar:AuditRecord {
                        id: $audit_id,
                        dataset_id: $dataset_id,
                        script_path: $script_path,
                        commit_sha: $commit_sha,
                        status: $status,
                        computed_effect: $computed_effect
                    })
                    CREATE (ap:AnalysisPlan {
                        id: $plan_id,
                        dataset_id: $dataset_id,
                        treatment: $treatment,
                        outcome: $outcome
                    })
                    CREATE (d)-[:HAS_AUDIT]->(ar)-[:AUDITS]->(ap)
                    WITH ap
                    UNWIND $control_uids AS c_uid
                    MATCH (v:Variable {uid: c_uid})
                    CREATE (ap)-[:CONTROLS_FOR]->(v)
                    """,
                    {
                        **audit,
                        "plan_id": f"plan_{audit['audit_id']}",
                        "control_uids": [
                            f"{audit['dataset_id']}:{c}" for c in audit["controls"]
                        ],
                    },
                )

        store.run_in_commit_tx(_seed)

        # Create native Relate indexes outside write transaction
        store.query("CREATE INDEX var_uid_idx IF NOT EXISTS FOR (v:Variable) ON (v.uid)")
        store.query("CREATE INDEX var_ds_idx IF NOT EXISTS FOR (v:Variable) ON (v.dataset_id)")
        store.query(
            "CREATE FULLTEXT INDEX dataset_ft IF NOT EXISTS "
            "FOR (d:Dataset) ON EACH [d.title, d.archetype, d.description]"
        )

        engine = CausalEngine(store)
        v_bad = engine.verify_adjustment_set(
            "hospital_berkson", "drug_treatment", "recovery_score", ["age", "hospitalized"]
        )
        v_good = engine.verify_adjustment_set(
            "hospital_berkson", "drug_treatment", "recovery_score", ["age"]
        )
        blast = engine.stage_dag_revision(
            "hospital_berkson",
            add_edges=[("disease_severity", "drug_treatment")],
            commit=False,
        )
        print(f"Built {DB_PATH} successfully ({len(DATASETS)} DAGs, 6 CSVs, {len(HISTORICAL_AUDITS)} AuditRecords).")
        print("Sanity [Berkson BAD ]:", v_bad.valid, "|", v_bad.opened_bias_paths)
        print("Sanity [Berkson GOOD]:", v_good.valid, "| minimal:", v_good.minimal_valid_controls)
        print("Sanity [Blast Radius]: newly_broken =", blast["newly_broken_count"])


if __name__ == "__main__":
    build_store()