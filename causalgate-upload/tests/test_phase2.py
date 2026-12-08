"""Phase 2 tests: AST/SQL interceptor, CATE true-negatives, DAG falsifier & registry."""

from __future__ import annotations

from pathlib import Path
import shutil
import pytest

from causalgate.db import RelateStore
from causalgate.engine import CausalEngine
from causalgate.interceptor import audit_analysis_code
from causalgate.registry import log_audit_record, register_causal_graph
from causalgate.stats import run_falsification_for_dataset

ROOT = Path(__file__).resolve().parents[1]
COMMITTED_DB = ROOT / "data" / "causalgate.rl"
CSV_DIR = ROOT / "data" / "csv"


@pytest.fixture()
def temp_engine(tmp_path: Path):
    db_copy = tmp_path / "causalgate_p2.rl"
    shutil.copy2(COMMITTED_DB, db_copy)
    with RelateStore(db_copy) as store:
        yield CausalEngine(store)


def test_python_row_filter_berkson_blocked_and_flips_sign(temp_engine: CausalEngine):
    """Sneaky row filter df[df['hospitalized'] == 1] must be blocked & show sign flip."""
    code = """
import statsmodels.formula.api as smf
sub = df[df["hospitalized"] == 1]
model = smf.ols("recovery_score ~ drug_treatment + age", data=sub).fit()
"""
    res = audit_analysis_code(temp_engine, code, "hospital_berkson")
    assert res["status"] == "BLOCKED"
    assert any(f["column"] == "hospitalized" for f in res["blocked_selection_filters"])
    assert res["rewritten_code"] is not None
    assert "hospitalized" not in res["rewritten_code"]

    emp = res["empirical_comparison"]
    assert emp is not None
    # Filtering hospitalized == 1 flips a true +4.0 effect negative!
    assert emp["proposed_code_estimate"]["estimate"] < 0
    assert emp["repaired_code_estimate"]["estimate"] > 3.0
    assert emp["sign_flipped"] is True


def test_valid_pretreatment_cate_filter_allowed_zero_false_positive(temp_engine: CausalEngine):
    """Pre-treatment subgroup filter df[df['age'] >= 65] MUST be allowed with CATE note."""
    code = """
import statsmodels.formula.api as smf
seniors = df[df["age"] >= 65]
model = smf.ols("recovery_score ~ drug_treatment + age", data=seniors).fit()
"""
    res = audit_analysis_code(temp_engine, code, "hospital_berkson")
    assert res["status"] == "ALLOWED"
    assert len(res["blocked_selection_filters"]) == 0
    assert any(f["column"] == "age" for f in res["safe_cate_filters"])
    assert any("CATE" in note for note in res["cate_notes"])


def test_python_kitchen_sink_drop_catches_mediator_leakage(temp_engine: CausalEngine):
    """df.drop(columns=['revenue']) silently pulls in post-treatment mediator website_clicks."""
    code = """
from sklearn.linear_model import LinearRegression
X = df.drop(columns=["revenue"])
y = df["revenue"]
LinearRegression().fit(X, y)
"""
    res = audit_analysis_code(temp_engine, code, "ad_spend_mediator")
    assert res["status"] == "BLOCKED"
    assert "website_clicks" in res["verdict"]["forbidden_controls"]
    assert res["verdict"]["minimal_valid_controls"] == ["seasonality"]


def test_sql_where_collider_blocked_and_sign_flips(temp_engine: CausalEngine):
    """SQL WHERE support_ticket = 1 creates Berkson bias on SaaS coaching ROI."""
    sql = """
    SELECT onboarding_coaching, plan_tier, AVG(annual_spend) AS avg_spend
    FROM saas_accounts
    WHERE support_ticket = 1
    GROUP BY onboarding_coaching, plan_tier
    """
    res = audit_analysis_code(temp_engine, sql, "saas_churn_collider", language="sql")
    assert res["status"] == "BLOCKED"
    assert any(f["column"] == "support_ticket" for f in res["blocked_selection_filters"])
    assert res["empirical_comparison"]["proposed_code_estimate"]["estimate"] < 0
    assert res["empirical_comparison"]["repaired_code_estimate"]["estimate"] > 250


def test_sql_inner_join_collider_detected(temp_engine: CausalEngine):
    """Silent INNER JOIN onto support_ticket table must trigger collider selection block."""
    sql = """
    SELECT a.onboarding_coaching, a.plan_tier, AVG(a.annual_spend)
    FROM accounts a
    INNER JOIN support_ticket st ON a.id = st.account_id
    GROUP BY a.onboarding_coaching, a.plan_tier
    """
    res = audit_analysis_code(temp_engine, sql, "saas_churn_collider", language="sql")
    assert res["status"] == "BLOCKED"
    assert any(f["source"] == "sql_inner_join" for f in res["blocked_selection_filters"])


def test_empirical_falsifier_accepts_true_dag_and_rejects_garbage_dag(temp_engine: CausalEngine):
    csv_file = str(CSV_DIR / "hospital_berkson.csv")

    # 1. True DAG must pass empirical falsification (age _||_ hospitalized | drug_treatment)
    true_report = run_falsification_for_dataset(temp_engine, "hospital_berkson", csv_file)
    assert true_report["falsified"] is False
    assert true_report["claims_tested"] >= 1

    # 2. Hallucinated agent DAG omitting drug_treatment -> hospitalized MUST be rejected
    garbage = register_causal_graph(
        engine=temp_engine,
        dataset_id="bad_agent_dag",
        title="Hallucinated Hospital DAG",
        variables=[
            {"name": "age", "observed": True},
            {"name": "drug_treatment", "observed": True},
            {"name": "hospitalized", "observed": True},
            {"name": "recovery_score", "observed": True},
        ],
        edges=[
            ("age", "drug_treatment"),
            ("age", "recovery_score"),
            ("drug_treatment", "recovery_score"),
            ("hospitalized", "recovery_score"),
        ],
        default_treatment="drug_treatment",
        default_outcome="recovery_score",
        csv_path=csv_file,
        reject_if_falsified=True,
    )
    assert garbage["registered"] is False
    assert garbage["status"] == "REJECTED_FALSIFIED_BY_DATA"
    assert garbage["falsification_report"]["violations_count"] >= 1


def test_register_custom_dag_and_audit_blast_radius(temp_engine: CausalEngine):
    """End-to-end: register valid DAG -> log approved audit -> stage edge -> detect blast radius."""
    reg = register_causal_graph(
        engine=temp_engine,
        dataset_id="custom_pricing",
        title="Custom Pricing Policy DAG",
        variables=[
            {"name": "region", "observed": True},
            {"name": "discount", "observed": True},
            {"name": "demand_shock", "observed": False},
            {"name": "revenue", "observed": True},
        ],
        edges=[
            ("region", "discount"),
            ("region", "revenue"),
            ("discount", "revenue"),
            ("demand_shock", "revenue"),
        ],
        default_treatment="discount",
        default_outcome="revenue",
    )
    assert reg["registered"] is True

    logged = log_audit_record(
        engine=temp_engine,
        dataset_id="custom_pricing",
        script_path="pricing/q4_promo_eval.py",
        status="APPROVED",
        treatment="discount",
        outcome="revenue",
        controls=["region"],
        computed_effect=12.4,
    )
    assert logged["status"] == "APPROVED"

    # Now discover that latent demand_shock also caused discount -> breaks the approved script!
    blast = temp_engine.stage_dag_revision(
        "custom_pricing",
        add_edges=[("demand_shock", "discount")],
        commit=False,
    )
    assert blast["newly_broken_count"] == 1
    assert blast["newly_broken"][0]["script_path"] == "pricing/q4_promo_eval.py"