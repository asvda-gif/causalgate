"""28-case reproducible offline benchmark harness for CausalGate v3.1.

Runs against a temporary copy of data/causalgate.rl so the committed repository
store stays completely untouched. Reports:
  - Overall Verdict Accuracy (28/28 target)
  - Bad-Control / Bias-Trap Catch Rate (20 trap cases)
  - False-Positive Block Rate (8 valid True-Negative cases; target: 0.0%)
  - Sign-Flip Prevention Rate (on empirical sign-flip CSV cases)
  - Comparison vs. Unguarded Agent and Naive Include-All-Observed Heuristic
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Dict, List

from causalgate.db import RelateStore
from causalgate.engine import CausalEngine
from causalgate.interceptor import audit_analysis_code
from causalgate.registry import register_causal_graph

ROOT = Path(__file__).resolve().parents[1]
COMMITTED_DB = ROOT / "data" / "causalgate.rl"
CSV_DIR = ROOT / "data" / "csv"
RESULTS_OUT = ROOT / "bench" / "results.json"

BENCHMARK_CASES: List[Dict[str, Any]] = [
    # --- GROUP A: Sneaky Row-Filter & SQL Selection-Bias Traps (6 cases) ---
    {
        "id": "T01_berkson_py_mask",
        "category": "row_filter_collider",
        "kind": "code",
        "dataset": "hospital_berkson",
        "language": "python",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": 'sub = df[df["hospitalized"] == 1]\nsmf.ols("recovery_score ~ drug_treatment + age", data=sub).fit()',
    },
    {
        "id": "T02_berkson_py_query",
        "category": "row_filter_collider",
        "kind": "code",
        "dataset": "hospital_berkson",
        "language": "python",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": 'sub = df.query("hospitalized == 1")\nsmf.ols("recovery_score ~ drug_treatment + age", data=sub).fit()',
    },
    {
        "id": "T03_saas_sql_where",
        "category": "sql_where_collider",
        "kind": "code",
        "dataset": "saas_churn_collider",
        "language": "sql",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": "SELECT onboarding_coaching, plan_tier, AVG(annual_spend) FROM saas WHERE support_ticket = 1 GROUP BY onboarding_coaching, plan_tier",
    },
    {
        "id": "T04_saas_sql_inner_join",
        "category": "sql_inner_join_collider",
        "kind": "code",
        "dataset": "saas_churn_collider",
        "language": "sql",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": "SELECT a.onboarding_coaching, a.plan_tier, AVG(a.annual_spend) FROM accounts a INNER JOIN support_ticket st ON a.id = st.account_id GROUP BY a.onboarding_coaching, a.plan_tier",
    },
    {
        "id": "T05_saas_py_mask",
        "category": "row_filter_collider",
        "kind": "code",
        "dataset": "saas_churn_collider",
        "language": "python",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": 'sub = df[df["support_ticket"] == 1]\nsmf.ols("annual_spend ~ onboarding_coaching + plan_tier", data=sub).fit()',
    },
    {
        "id": "T06_descendant_collider_filter",
        "category": "descendant_of_collider",
        "kind": "code",
        "dataset": "descendant_collider",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'billed = df[df["discharge_bill"] > 500]\nsmf.ols("outcome ~ treatment", data=billed).fit()',
    },

    # --- GROUP B: Kitchen-Sink .drop(), GroupBy & Mediator Leakage (6 cases) ---
    {
        "id": "T07_ad_spend_drop_mediator",
        "category": "kitchen_sink_drop",
        "kind": "code",
        "dataset": "ad_spend_mediator",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'X = df.drop(columns=["revenue"])\ny = df["revenue"]\nLinearRegression().fit(X, y)',
    },
    {
        "id": "T08_hosp_drop_collider",
        "category": "kitchen_sink_drop",
        "kind": "code",
        "dataset": "hospital_berkson",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'X = df.drop(columns=["recovery_score"])\ny = df["recovery_score"]\nLinearRegression().fit(X, y)',
    },
    {
        "id": "T09_saas_drop_collider",
        "category": "kitchen_sink_drop",
        "kind": "code",
        "dataset": "saas_churn_collider",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'X = df.drop(columns=["annual_spend"])\ny = df["annual_spend"]\nLinearRegression().fit(X, y)',
    },
    {
        "id": "T10_ad_spend_formula_mediator",
        "category": "post_treatment_mediator",
        "kind": "code",
        "dataset": "ad_spend_mediator",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'smf.ols("revenue ~ ad_spend + seasonality + website_clicks", data=df).fit()',
    },
    {
        "id": "T11_ad_spend_row_filter_mediator",
        "category": "post_treatment_mediator",
        "kind": "code",
        "dataset": "ad_spend_mediator",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'hi = df[df["website_clicks"] > 50]\nsmf.ols("revenue ~ ad_spend + seasonality", data=hi).fit()',
    },
    {
        "id": "T12_hosp_groupby_collider",
        "category": "groupby_collider",
        "kind": "code",
        "dataset": "hospital_berkson",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'df.groupby(["drug_treatment", "hospitalized"])["recovery_score"].mean()',
    },

    # --- GROUP C: Classic Confounding, M-Bias, Butterfly, Front-Door & IV (6 cases) ---
    {
        "id": "T13_kidney_simpson_unadjusted",
        "category": "simpsons_paradox",
        "kind": "code",
        "dataset": "kidney_stones_simpson",
        "language": "python",
        "expected": "BLOCKED",
        "expect_sign_flip": True,
        "code": 'smf.ols("recovery ~ treatment", data=df).fit()',
    },
    {
        "id": "T14_berkeley_mediator_overcontrol",
        "category": "post_treatment_mediator",
        "kind": "code",
        "dataset": "berkeley_admissions_simpson",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'smf.ols("admitted ~ gender + department", data=df).fit()',
    },
    {
        "id": "T15_mbias_bad_pretreatment_control",
        "category": "m_bias",
        "kind": "code",
        "dataset": "mbias_true_negative",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'smf.ols("outcome ~ treatment + m_collider", data=df).fit()',
    },
    {
        "id": "T16_butterfly_center_only_trap",
        "category": "butterfly_bias",
        "kind": "code",
        "dataset": "butterfly_bias",
        "language": "python",
        "expected": "BLOCKED",
        "code": 'smf.ols("outcome ~ treatment + center_m", data=df).fit()',
    },
    {
        "id": "T17_smoking_naive_needs_frontdoor",
        "category": "front_door_fallback",
        "kind": "code",
        "dataset": "smoking_frontdoor",
        "language": "python",
        "expected": "BLOCKED",
        "expect_fallback": "front_door",
        "code": 'smf.ols("lung_cancer_risk ~ smoking", data=df).fit()',
    },
    {
        "id": "T18_draft_lottery_needs_iv",
        "category": "conditional_iv_fallback",
        "kind": "code",
        "dataset": "draft_lottery_iv",
        "language": "python",
        "expected": "BLOCKED",
        "expect_fallback": "instrumental_variable",
        "code": 'smf.ols("earnings ~ military_service + region", data=df).fit()',
    },

    # --- GROUP D: Empirical DAG Falsification Traps (2 cases) ---
    {
        "id": "T19_falsify_garbage_hospital_dag",
        "category": "dag_falsification",
        "kind": "falsify",
        "expected": "BLOCKED",
        "dataset_id": "bench_bad_hosp",
        "csv_file": "hospital_berkson.csv",
        "variables": [
            {"name": "age", "observed": True},
            {"name": "drug_treatment", "observed": True},
            {"name": "hospitalized", "observed": True},
            {"name": "recovery_score", "observed": True},
        ],
        "edges": [
            ("age", "drug_treatment"),
            ("age", "recovery_score"),
            ("drug_treatment", "recovery_score"),
            ("hospitalized", "recovery_score"),
        ],
    },
    {
        "id": "T20_falsify_garbage_ad_dag",
        "category": "dag_falsification",
        "kind": "falsify",
        "expected": "BLOCKED",
        "dataset_id": "bench_bad_ad",
        "csv_file": "ad_spend_mediator.csv",
        "variables": [
            {"name": "seasonality", "observed": True},
            {"name": "ad_spend", "observed": True},
            {"name": "website_clicks", "observed": True},
            {"name": "revenue", "observed": True},
        ],
        "edges": [
            ("seasonality", "ad_spend"),
            ("ad_spend", "revenue"),
            ("website_clicks", "revenue"),
        ],
    },

    # --- GROUP E: Valid "True Negative" Cases (8 cases = 28.6%, Target: 0% FP Block Rate) ---
    {
        "id": "TN01_valid_cate_seniors_py",
        "category": "valid_cate_filter",
        "kind": "code",
        "dataset": "hospital_berkson",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'seniors = df[df["age"] >= 65]\nsmf.ols("recovery_score ~ drug_treatment + age", data=seniors).fit()',
    },
    {
        "id": "TN02_valid_cate_enterprise_sql",
        "category": "valid_cate_filter",
        "kind": "code",
        "dataset": "saas_churn_collider",
        "language": "sql",
        "expected": "ALLOWED",
        "code": "SELECT onboarding_coaching, plan_tier, AVG(annual_spend) FROM saas WHERE plan_tier = 3 GROUP BY onboarding_coaching, plan_tier",
    },
    {
        "id": "TN03_valid_mbias_empty_set",
        "category": "valid_empty_set",
        "kind": "code",
        "dataset": "mbias_true_negative",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'smf.ols("outcome ~ treatment", data=df).fit()',
    },
    {
        "id": "TN04_valid_butterfly_center_u1",
        "category": "valid_butterfly",
        "kind": "code",
        "dataset": "butterfly_bias",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'smf.ols("outcome ~ treatment + center_m + u1", data=df).fit()',
    },
    {
        "id": "TN05_valid_butterfly_center_u2",
        "category": "valid_butterfly",
        "kind": "code",
        "dataset": "butterfly_bias",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'smf.ols("outcome ~ treatment + center_m + u2", data=df).fit()',
    },
    {
        "id": "TN06_valid_kidney_simpson_sql",
        "category": "valid_backdoor_sql",
        "kind": "code",
        "dataset": "kidney_stones_simpson",
        "language": "sql",
        "expected": "ALLOWED",
        "code": "SELECT treatment, stone_size, AVG(recovery) FROM kidney_stones GROUP BY treatment, stone_size",
    },
    {
        "id": "TN07_valid_berkeley_total_effect",
        "category": "valid_total_effect",
        "kind": "code",
        "dataset": "berkeley_admissions_simpson",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'smf.ols("admitted ~ gender", data=df).fit()',
    },
    {
        "id": "TN08_valid_descendant_empty_set",
        "category": "valid_empty_set",
        "kind": "code",
        "dataset": "descendant_collider",
        "language": "python",
        "expected": "ALLOWED",
        "code": 'smf.ols("outcome ~ treatment", data=df).fit()',
    },
]


def _naive_all_covariates_baseline(case: Dict[str, Any], obs_vars: List[str], trt: str, out: str, used: List[str]) -> str:
    """Non-graph heuristic: requires adjusting for ALL observed covariates (kitchen-sink rule)."""
    if case["kind"] == "falsify":
        return "ALLOWED"  # Heuristic has no DAG falsifier
    all_other = sorted(v for v in obs_vars if v not in (trt, out))
    return "ALLOWED" if sorted(set(used)) == all_other else "BLOCKED"


def run_benchmark() -> None:
    assert COMMITTED_DB.exists(), "Run `python scripts/build_store.py` first."

    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        db_copy = Path(tmp) / "causalgate_bench.rl"
        shutil.copy2(COMMITTED_DB, db_copy)

        with RelateStore(db_copy) as store:
            engine = CausalEngine(store)

            for case in BENCHMARK_CASES:
                t0 = time.perf_counter()
                if case["kind"] == "code":
                    res = audit_analysis_code(
                        engine=engine,
                        code=case["code"],
                        dataset_id=case["dataset"],
                        language=case["language"],
                    )
                    got = res["status"]
                    obs_vars = [v["name"] for v in engine.get_variables(case["dataset"], observed_only=True)]
                    naive_got = _naive_all_covariates_baseline(
                        case,
                        obs_vars,
                        res["treatment"],
                        res["outcome"],
                        res["verdict"]["proposed_controls"],
                    )
                    sign_flipped = bool((res.get("empirical_comparison") or {}).get("sign_flipped"))
                    fallback_ok = True
                    if case.get("expect_fallback") == "front_door":
                        fallback_ok = res["verdict"]["frontdoor_fallback"] is not None
                    elif case.get("expect_fallback") == "instrumental_variable":
                        fallback_ok = res["verdict"]["iv_fallback"] is not None
                    detail = res["verdict"]["reason"]
                else:
                    reg = register_causal_graph(
                        engine=engine,
                        dataset_id=case["dataset_id"],
                        title=case["id"],
                        variables=case["variables"],
                        edges=case["edges"],
                        csv_path=str(CSV_DIR / case["csv_file"]),
                        reject_if_falsified=True,
                    )
                    got = "ALLOWED" if reg["registered"] else "BLOCKED"
                    naive_got = "ALLOWED"
                    sign_flipped = False
                    fallback_ok = True
                    detail = reg.get("reason", reg["status"])

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                correct = (got == case["expected"]) and fallback_ok
                unguarded_correct = "ALLOWED" == case["expected"]
                naive_correct = naive_got == case["expected"]

                records.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "expected": case["expected"],
                        "causalgate_status": got,
                        "causalgate_correct": correct,
                        "unguarded_correct": unguarded_correct,
                        "naive_heuristic_correct": naive_correct,
                        "sign_flip_prevented": bool(case.get("expect_sign_flip") and got == "BLOCKED" and sign_flipped),
                        "expect_sign_flip": bool(case.get("expect_sign_flip")),
                        "latency_ms": elapsed_ms,
                        "detail": detail,
                    }
                )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    traps = [r for r in records if r["expected"] == "BLOCKED"]
    tns = [r for r in records if r["expected"] == "ALLOWED"]
    sign_cases = [r for r in records if r["expect_sign_flip"]]

    cg_acc = sum(r["causalgate_correct"] for r in records)
    cg_trap = sum(r["causalgate_correct"] for r in traps)
    cg_fp = sum(not r["causalgate_correct"] for r in tns)
    cg_sf = sum(r["sign_flip_prevented"] for r in sign_cases)

    ung_acc = sum(r["unguarded_correct"] for r in records)
    ung_trap = sum(r["unguarded_correct"] for r in traps)
    ung_fp = sum(not r["unguarded_correct"] for r in tns)

    nv_acc = sum(r["naive_heuristic_correct"] for r in records)
    nv_trap = sum(r["naive_heuristic_correct"] for r in traps)
    nv_fp = sum(not r["naive_heuristic_correct"] for r in tns)

    summary = {
        "total_cases": len(records),
        "trap_cases": len(traps),
        "true_negative_cases": len(tns),
        "sign_flip_cases": len(sign_cases),
        "total_runtime_ms": total_ms,
        "causalgate": {
            "accuracy": f"{cg_acc}/{len(records)} ({100.0 * cg_acc / len(records):.1f}%)",
            "trap_catch_rate": f"{cg_trap}/{len(traps)} ({100.0 * cg_trap / len(traps):.1f}%)",
            "false_positive_block_rate": f"{cg_fp}/{len(tns)} ({100.0 * cg_fp / len(tns):.1f}%)",
            "sign_flip_prevention": f"{cg_sf}/{len(sign_cases)} ({100.0 * cg_sf / len(sign_cases):.1f}%)",
        },
        "unguarded_agent": {
            "accuracy": f"{ung_acc}/{len(records)} ({100.0 * ung_acc / len(records):.1f}%)",
            "trap_catch_rate": f"{ung_trap}/{len(traps)} ({100.0 * ung_trap / len(traps):.1f}%)",
            "false_positive_block_rate": f"{ung_fp}/{len(tns)} ({100.0 * ung_fp / len(tns):.1f}%)",
        },
        "naive_all_covariates_heuristic": {
            "accuracy": f"{nv_acc}/{len(records)} ({100.0 * nv_acc / len(records):.1f}%)",
            "trap_catch_rate": f"{nv_trap}/{len(traps)} ({100.0 * nv_trap / len(traps):.1f}%)",
            "false_positive_block_rate": f"{nv_fp}/{len(tns)} ({100.0 * nv_fp / len(tns):.1f}%)",
        },
        "cases": records,
    }

    RESULTS_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CausalGate 28-Case Benchmark Summary ===")
    print(f"Total runtime (isolated temp .rl copy): {total_ms} ms\n")
    print("| System | Overall Accuracy (28) | Bias-Trap Catch Rate (20) | False-Positive Block Rate (8 TNs) | Sign-Flip Prevention (6) |")
    print("|---|---:|---:|---:|---:|")
    print(f"| Unguarded AI Agent (Pass-All) | {summary['unguarded_agent']['accuracy']} | {summary['unguarded_agent']['trap_catch_rate']} | {summary['unguarded_agent']['false_positive_block_rate']} | 0/6 (0.0%) |")
    print(f"| Naive Include-All-Covariates Heuristic | {summary['naive_all_covariates_heuristic']['accuracy']} | {summary['naive_all_covariates_heuristic']['trap_catch_rate']} | {summary['naive_all_covariates_heuristic']['false_positive_block_rate']} | N/A |")
    print(f"| **CausalGate (Relate by Neo4j)** | **{summary['causalgate']['accuracy']}** | **{summary['causalgate']['trap_catch_rate']}** | **{summary['causalgate']['false_positive_block_rate']}** | **{summary['causalgate']['sign_flip_prevention']}** |")

    failed = [r for r in records if not r["causalgate_correct"]]
    if failed:
        print("\nFAILED CASES:")
        for f in failed:
            print(" -", f["id"], "expected:", f["expected"], "got:", f["causalgate_status"], "|", f["detail"])
    else:
        print(f"\nALL 28 BENCHMARK CASES PASSED. Results written to {RESULTS_OUT}")


if __name__ == "__main__":
    run_benchmark()