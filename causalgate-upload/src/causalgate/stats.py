"""Statistical estimators and unified residualized Holm-Bonferroni DAG falsifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import statsmodels.api as sm

from .engine import CausalEngine


def _to_numeric_series(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float).to_numpy()
    return series.astype("category").cat.codes.astype(float).to_numpy()


def _residualize(y: np.ndarray, Z_df: pd.DataFrame) -> Tuple[np.ndarray, int]:
    """OLS-residualize 1D array `y` on mixed-type covariates `Z_df`."""
    n = len(y)
    if Z_df.shape[1] == 0:
        return y - np.mean(y), 0
    X_enc = pd.get_dummies(Z_df, drop_first=True, dtype=float)
    X_mat = np.column_stack([np.ones(n), X_enc.to_numpy(dtype=float)])
    beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    resid = y - X_mat @ beta
    return resid, X_enc.shape[1]


def test_conditional_independence(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: Sequence[str] = (),
) -> Dict[str, Any]:
    """Unified residualized conditional-independence test (Pearson & Spearman Fisher-z)."""
    cols = [x, y] + [c for c in z if c not in (x, y)]
    sub = df[cols].dropna()
    n = len(sub)
    if n < len(cols) + 5:
        return {
            "x": x,
            "y": y,
            "z": list(z),
            "n": n,
            "pearson_r": 0.0,
            "spearman_r": 0.0,
            "effect_size": 0.0,
            "raw_p": 1.0,
            "note": "Insufficient sample size after dropping nulls.",
        }

    x_arr = _to_numeric_series(sub[x])
    y_arr = _to_numeric_series(sub[y])
    z_df = sub[[c for c in z if c not in (x, y)]]

    rx, k_params = _residualize(x_arr, z_df)
    ry, _ = _residualize(y_arr, z_df)

    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return {
            "x": x,
            "y": y,
            "z": list(z),
            "n": n,
            "pearson_r": 0.0,
            "spearman_r": 0.0,
            "effect_size": 0.0,
            "raw_p": 1.0,
        }

    pearson_r = float(np.corrcoef(rx, ry)[0, 1])
    spearman_res = scipy_stats.spearmanr(rx, ry)
    spearman_r = float(spearman_res.statistic) if np.isfinite(spearman_res.statistic) else 0.0

    # Fisher's z-test on the stronger of Pearson vs. Spearman to catch monotonic nonlinearity
    dom_r = pearson_r if abs(pearson_r) >= abs(spearman_r) else spearman_r
    dom_r_clipped = float(np.clip(dom_r, -0.999999, 0.999999))
    dof_eff = max(1, n - k_params - 3)
    z_stat = float(np.arctanh(dom_r_clipped) * np.sqrt(dof_eff))
    raw_p = float(2.0 * (1.0 - scipy_stats.norm.cdf(abs(z_stat))))

    return {
        "x": x,
        "y": y,
        "z": list(z),
        "n": n,
        "pearson_r": round(pearson_r, 4),
        "spearman_r": round(spearman_r, 4),
        "effect_size": round(abs(dom_r), 4),
        "raw_p": raw_p,
    }


def falsify_dag_against_data(
    claims: List[Dict[str, Any]],
    untestable_pairs: List[Tuple[str, str]],
    csv_path: str | Path,
    alpha: float = 0.01,
    min_effect_size: float = 0.08,
) -> Dict[str, Any]:
    """Apply Holm-Bonferroni corrected conditional-independence tests to implied DAG claims."""
    df = pd.read_csv(csv_path)
    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for claim in claims:
        needed = [claim["x"], claim["y"]] + list(claim["z"])
        missing = [c for c in needed if c not in df.columns]
        if missing:
            skipped.append({**claim, "missing_columns": missing})
            continue
        results.append(test_conditional_independence(df, claim["x"], claim["y"], claim["z"]))

    m = len(results)
    if m == 0:
        return {
            "status": "untestable_no_observed_independencies",
            "falsified": False,
            "claims_tested": 0,
            "violations_count": 0,
            "untestable_due_to_latents": untestable_pairs,
            "skipped_missing_columns": skipped,
            "violations": [],
            "all_tests": [],
        }

    # Holm-Bonferroni step-down adjustment
    order = sorted(range(m), key=lambda idx: results[idx]["raw_p"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * results[idx]["raw_p"])
        running_max = max(running_max, adj)
        results[idx]["holm_p"] = running_max
        results[idx]["violated"] = bool(
            running_max < alpha and results[idx]["effect_size"] >= min_effect_size
        )

    violations = [r for r in results if r["violated"]]
    falsified = len(violations) > 0
    return {
        "status": "falsified" if falsified else "empirically_unfalsified",
        "falsified": falsified,
        "alpha": alpha,
        "min_effect_size": min_effect_size,
        "claims_tested": m,
        "violations_count": len(violations),
        "untestable_due_to_latents": untestable_pairs,
        "skipped_missing_columns": skipped,
        "violations": violations,
        "all_tests": results,
    }


def apply_row_filters(
    df: pd.DataFrame, filters: Sequence[Dict[str, Any]]
) -> pd.DataFrame:
    """Apply parsed selection filters (==, !=, >, >=, <, <=) to a DataFrame copy."""
    sub = df.copy()
    for f in filters:
        col = f.get("column")
        op = f.get("op")
        val = f.get("value")
        if col not in sub.columns or val is None or op is None:
            continue
        if op in ("==", "="):
            sub = sub[sub[col] == val]
        elif op in ("!=", "<>"):
            sub = sub[sub[col] != val]
        elif op == ">":
            sub = sub[sub[col] > val]
        elif op == ">=":
            sub = sub[sub[col] >= val]
        elif op == "<":
            sub = sub[sub[col] < val]
        elif op == "<=":
            sub = sub[sub[col] <= val]
    return sub


def estimate_ols_effect(
    csv_path: str | Path,
    treatment: str,
    outcome: str,
    controls: Sequence[str] = (),
    selection_filters: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Compute real OLS treatment effect + SE + p-value on a CSV dataset."""
    df = pd.read_csv(csv_path)
    if selection_filters:
        df = apply_row_filters(df, selection_filters)

    keep_cols = [outcome, treatment] + [
        c for c in controls if c not in (outcome, treatment) and c in df.columns
    ]
    sub = df[keep_cols].dropna()
    if len(sub) < len(keep_cols) + 3:
        return {"error": "Too few rows after filtering to estimate OLS.", "n": len(sub)}

    y = _to_numeric_series(sub[outcome])
    x_cols = [treatment] + [c for c in controls if c not in (outcome, treatment) and c in sub.columns]
    X_df = pd.get_dummies(sub[x_cols], drop_first=True, dtype=float)
    X_mat = sm.add_constant(X_df, has_constant="add")
    model = sm.OLS(y, X_mat).fit()

    est = float(model.params[treatment])
    se = float(model.bse[treatment])
    pval = float(model.pvalues[treatment])
    return {
        "n": int(len(sub)),
        "estimate": round(est, 4),
        "std_error": round(se, 4),
        "p_value": pval,
        "ci_95": [round(est - 1.96 * se, 4), round(est + 1.96 * se, 4)],
        "sign": "positive" if est > 0 else ("negative" if est < 0 else "zero"),
    }


def estimate_frontdoor_linear(
    csv_path: str | Path,
    treatment: str,
    mediator: str,
    outcome: str,
) -> Dict[str, Any]:
    """Linear two-stage Front-Door estimator (beta_XM * beta_MY|X)."""
    df = pd.read_csv(csv_path)[[treatment, mediator, outcome]].dropna()
    m1 = sm.OLS(df[mediator], sm.add_constant(df[[treatment]])).fit()
    m2 = sm.OLS(df[outcome], sm.add_constant(df[[mediator, treatment]])).fit()
    beta_xm = float(m1.params[treatment])
    beta_my = float(m2.params[mediator])
    est = beta_xm * beta_my
    return {
        "n": int(len(df)),
        "estimate": round(est, 4),
        "beta_xm": round(beta_xm, 4),
        "beta_my_given_x": round(beta_my, 4),
        "assumptions": (
            "Linear two-stage Front-Door estimator assumes linear additive structural "
            "equations; nonparametric Front-Door adjustment requires positivity P(M|X) > 0."
        ),
    }


def run_falsification_for_dataset(
    engine: CausalEngine,
    dataset_id: str,
    csv_path: str | Path,
    alpha: float = 0.01,
    min_effect_size: float = 0.08,
) -> Dict[str, Any]:
    """Convenience helper combining Relate Cypher independence enumeration + CSV testing."""
    indep = engine.enumerate_testable_independencies(dataset_id)
    return falsify_dag_against_data(
        claims=indep["testable_claims"],
        untestable_pairs=indep["untestable_due_to_latents"],
        csv_path=csv_path,
        alpha=alpha,
        min_effect_size=min_effect_size,
    )