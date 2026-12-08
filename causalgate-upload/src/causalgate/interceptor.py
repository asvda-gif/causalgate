"""Python AST (with symbol table) and sqlglot causal code interceptor."""

from __future__ import annotations

import ast
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import sqlglot
from sqlglot import exp

from .engine import CausalEngine
from .stats import estimate_frontdoor_linear, estimate_ols_effect

ROOT = Path(__file__).resolve().parents[2]


def _const_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -node.operand.value
    return None


def _const_str_list(node: ast.AST, list_vars: Dict[str, List[str]]) -> List[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        out = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
        return out
    if isinstance(node, ast.Name) and node.id in list_vars:
        return list(list_vars[node.id])
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return []


def _op_symbol(op: ast.cmpop) -> str:
    return {
        ast.Eq: "==",
        ast.NotEq: "!=",
        ast.Gt: ">",
        ast.GtE: ">=",
        ast.Lt: "<",
        ast.LtE: "<=",
    }.get(type(op), "==")


def _extract_col_from_expr(node: ast.AST) -> Optional[str]:
    # df["col"] or df['col']
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return node.slice.value
    # df.col
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _extract_filters_from_mask(mask: ast.AST) -> List[Dict[str, Any]]:
    """Extract column selection filters from pandas boolean masks."""
    filters: List[Dict[str, Any]] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            col = _extract_col_from_expr(node.left)
            val = _const_value(node.comparators[0])
            op = _op_symbol(node.ops[0])
            if col:
                filters.append(
                    {
                        "column": col,
                        "op": op,
                        "value": val,
                        "expr": ast.unparse(node),
                        "source": "row_filter",
                    }
                )
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            _walk(node.left)
            _walk(node.right)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "isin":
            col = _extract_col_from_expr(node.func.value)
            if col:
                filters.append(
                    {
                        "column": col,
                        "op": "in",
                        "value": None,
                        "expr": ast.unparse(node),
                        "source": "row_filter",
                    }
                )
            return
        col = _extract_col_from_expr(node)
        if col:
            filters.append(
                {
                    "column": col,
                    "op": "==",
                    "value": True,
                    "expr": ast.unparse(node),
                    "source": "row_filter",
                }
            )

    _walk(mask)
    return filters


def _extract_filters_from_query_str(
    query_str: str, known_vars: Set[str]
) -> List[Dict[str, Any]]:
    """Extract column filters from pandas df.query('col == 1 and age >= 65')."""
    filters: List[Dict[str, Any]] = []
    pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|>=|<=|>|<)\s*(['\"]?[^'\"\s&|()]+['\"]?)")
    for match in pattern.finditer(query_str):
        col, op, raw_val = match.group(1), match.group(2), match.group(3)
        if col not in known_vars:
            continue
        val: Any = raw_val.strip("'\"")
        if val.lower() == "true":
            val = True
        elif val.lower() == "false":
            val = False
        else:
            try:
                val = int(val)
            except ValueError:
                try:
                    val = float(val)
                except ValueError:
                    pass
        filters.append(
            {
                "column": col,
                "op": op,
                "value": val,
                "expr": match.group(0),
                "source": "df.query",
            }
        )
    return filters


def _parse_formula(formula: str) -> Tuple[Optional[str], List[str]]:
    if "~" not in formula:
        return None, []
    lhs, rhs = formula.split("~", 1)
    outcome = lhs.strip()
    # Handle C(var), I(var), Q('var'), interactions * / :
    tokens = re.split(r"[+*:(),-]", rhs)
    predictors: List[str] = []
    ignore = {"C", "I", "Q", "1", "0", "np", "log", "log1p", "bs"}
    for tok in tokens:
        t = tok.strip().strip("'\"")
        if not t or t in ignore or t[0].isdigit():
            continue
        if t not in predictors:
            predictors.append(t)
    return outcome, predictors


def parse_python_code(
    code: str,
    known_vars: Set[str],
    default_treatment: str,
    default_outcome: str,
) -> Dict[str, Any]:
    """Parse Python analytics code with an intra-procedural DataFrame/column symbol table."""
    tree = ast.parse(code)

    df_filters: Dict[str, List[Dict[str, Any]]] = {}
    list_vars: Dict[str, List[str]] = {}
    matrix_vars: Dict[str, Dict[str, Any]] = {}
    series_vars: Dict[str, Dict[str, Any]] = {}

    detected_outcome: Optional[str] = None
    detected_treatment: Optional[str] = None
    explicit_controls: List[str] = []
    active_filters: List[Dict[str, Any]] = []
    analysis_kind = "unknown"
    target_df_name: Optional[str] = None

    def _get_filters(df_name: Optional[str]) -> List[Dict[str, Any]]:
        return list(df_filters.get(df_name, [])) if df_name else []

    for node in tree.body:
        # Track assignments: lists, filtered DataFrames, .drop() feature matrices, Series
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            lhs = node.targets[0].id
            rhs = node.value

            # List of columns: cols = ["treatment", "age"]
            if isinstance(rhs, (ast.List, ast.Tuple)):
                cols = _const_str_list(rhs, list_vars)
                if cols:
                    list_vars[lhs] = cols
                continue

            # Filtered DataFrame: sub = df[df["hospitalized"] == 1]
            if isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Name):
                base_df = rhs.value.id
                # Check if slice is a column list (feature matrix) vs boolean mask
                if isinstance(rhs.slice, (ast.List, ast.Tuple)) or (
                    isinstance(rhs.slice, ast.Name) and rhs.slice.id in list_vars
                ):
                    cols = _const_str_list(rhs.slice, list_vars)
                    matrix_vars[lhs] = {
                        "df": base_df,
                        "cols": [c for c in cols if c in known_vars],
                        "source": "column_slice",
                    }
                elif isinstance(rhs.slice, ast.Constant) and isinstance(rhs.slice.value, str):
                    series_vars[lhs] = {"df": base_df, "col": rhs.slice.value}
                else:
                    new_filters = _extract_filters_from_mask(rhs.slice)
                    df_filters[lhs] = _get_filters(base_df) + new_filters
                continue

            # Method calls on DataFrame: df.query(...), df.drop(columns=...), df.copy(), df.dropna()
            if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute):
                attr = rhs.func.attr
                base_obj = rhs.func.value
                base_df = base_obj.id if isinstance(base_obj, ast.Name) else None

                if attr == "query" and rhs.args and isinstance(rhs.args[0], ast.Constant) and isinstance(rhs.args[0].value, str):
                    new_f = _extract_filters_from_query_str(rhs.args[0].value, known_vars)
                    df_filters[lhs] = _get_filters(base_df) + new_f
                    continue

                if attr == "drop":
                    dropped: List[str] = []
                    for kw in rhs.keywords:
                        if kw.arg == "columns":
                            dropped.extend(_const_str_list(kw.value, list_vars))
                    if not dropped and rhs.args:
                        dropped.extend(_const_str_list(rhs.args[0], list_vars))
                    remaining = sorted(v for v in known_vars if v not in set(dropped))
                    matrix_vars[lhs] = {
                        "df": base_df,
                        "cols": remaining,
                        "source": "kitchen_sink_drop",
                        "dropped": dropped,
                    }
                    df_filters[lhs] = _get_filters(base_df)
                    continue

                if attr in ("copy", "dropna", "reset_index") and base_df:
                    df_filters[lhs] = _get_filters(base_df)
                    continue

                # sm.add_constant(X)
                if attr == "add_constant" and rhs.args and isinstance(rhs.args[0], ast.Name):
                    src_name = rhs.args[0].id
                    if src_name in matrix_vars:
                        matrix_vars[lhs] = dict(matrix_vars[src_name])
                    continue

        # Scan all call nodes inside statements for regression / groupby calls
        for subnode in ast.walk(node):
            if not isinstance(subnode, ast.Call) or not isinstance(subnode.func, ast.Attribute):
                continue
            attr = subnode.func.attr

            # 1. statsmodels formula API: smf.ols("y ~ x + z", data=sub)
            if attr in ("ols", "logit", "glm") and subnode.args:
                if isinstance(subnode.args[0], ast.Constant) and isinstance(subnode.args[0].value, str):
                    out, preds = _parse_formula(subnode.args[0].value)
                    if out:
                        analysis_kind = f"statsmodels.{attr}"
                        detected_outcome = out
                        data_kw = next((k.value for k in subnode.keywords if k.arg == "data"), None)
                        if data_kw is None and len(subnode.args) >= 2:
                            data_kw = subnode.args[1]
                        if isinstance(data_kw, ast.Name):
                            target_df_name = data_kw.id
                            active_filters = _get_filters(target_df_name)
                        if default_treatment in preds:
                            detected_treatment = default_treatment
                        elif preds:
                            detected_treatment = preds[0]
                        explicit_controls = [
                            p for p in preds if p in known_vars and p not in (detected_treatment, detected_outcome)
                        ]

            # 2. statsmodels matrix API: sm.OLS(y, X)
            elif attr in ("OLS", "Logit", "GLM") and len(subnode.args) >= 2:
                analysis_kind = f"statsmodels.{attr}"
                y_arg, x_arg = subnode.args[0], subnode.args[1]
                if isinstance(y_arg, ast.Name) and y_arg.id in series_vars:
                    detected_outcome = series_vars[y_arg.id]["col"]
                    target_df_name = series_vars[y_arg.id]["df"]
                elif isinstance(y_arg, ast.Subscript) and isinstance(y_arg.value, ast.Name):
                    detected_outcome = _extract_col_from_expr(y_arg)
                    target_df_name = y_arg.value.id

                x_cols: List[str] = []
                if isinstance(x_arg, ast.Name) and x_arg.id in matrix_vars:
                    x_cols = matrix_vars[x_arg.id]["cols"]
                    target_df_name = target_df_name or matrix_vars[x_arg.id]["df"]
                elif isinstance(x_arg, ast.Subscript) and isinstance(x_arg.value, ast.Name):
                    x_cols = _const_str_list(x_arg.slice, list_vars)
                    target_df_name = target_df_name or x_arg.value.id
                elif isinstance(x_arg, ast.Call) and isinstance(x_arg.func, ast.Attribute) and x_arg.func.attr == "add_constant":
                    inner = x_arg.args[0]
                    if isinstance(inner, ast.Name) and inner.id in matrix_vars:
                        x_cols = matrix_vars[inner.id]["cols"]
                        target_df_name = target_df_name or matrix_vars[inner.id]["df"]
                    elif isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Name):
                        x_cols = _const_str_list(inner.slice, list_vars)
                        target_df_name = target_df_name or inner.value.id

                active_filters = _get_filters(target_df_name)
                if default_treatment in x_cols:
                    detected_treatment = default_treatment
                elif x_cols:
                    detected_treatment = x_cols[0]
                explicit_controls = [
                    c for c in x_cols if c in known_vars and c not in (detected_treatment, detected_outcome)
                ]

            # 3. scikit-learn .fit(X, y)
            elif attr == "fit" and len(subnode.args) >= 2:
                x_arg, y_arg = subnode.args[0], subnode.args[1]
                x_cols = []
                if isinstance(x_arg, ast.Name) and x_arg.id in matrix_vars:
                    analysis_kind = "sklearn.fit"
                    x_cols = matrix_vars[x_arg.id]["cols"]
                    target_df_name = matrix_vars[x_arg.id]["df"]
                elif isinstance(x_arg, ast.Subscript) and isinstance(x_arg.value, ast.Name):
                    analysis_kind = "sklearn.fit"
                    x_cols = _const_str_list(x_arg.slice, list_vars)
                    target_df_name = x_arg.value.id

                if x_cols:
                    if isinstance(y_arg, ast.Name) and y_arg.id in series_vars:
                        detected_outcome = series_vars[y_arg.id]["col"]
                    elif isinstance(y_arg, ast.Subscript):
                        detected_outcome = _extract_col_from_expr(y_arg)
                    active_filters = _get_filters(target_df_name)
                    detected_treatment = default_treatment if default_treatment in x_cols else x_cols[0]
                    explicit_controls = [
                        c for c in x_cols if c in known_vars and c not in (detected_treatment, detected_outcome)
                    ]

            # 4. pandas .groupby([...])[outcome].mean()
            elif attr == "groupby" and subnode.args:
                analysis_kind = "pandas.groupby"
                grp_cols = _const_str_list(subnode.args[0], list_vars)
                if isinstance(subnode.func.value, ast.Name):
                    target_df_name = subnode.func.value.id
                    active_filters = _get_filters(target_df_name)
                detected_treatment = default_treatment if default_treatment in grp_cols else (grp_cols[0] if grp_cols else default_treatment)
                detected_outcome = detected_outcome or default_outcome
                explicit_controls = [
                    c for c in grp_cols if c in known_vars and c not in (detected_treatment, detected_outcome)
                ]

    # If user wrote only a DataFrame filter without an explicit model call yet, still surface filters
    if not active_filters and df_filters:
        last_df = list(df_filters.keys())[-1]
        active_filters = df_filters[last_df]

    return {
        "language": "python",
        "analysis_kind": analysis_kind,
        "treatment": detected_treatment or default_treatment,
        "outcome": detected_outcome or default_outcome,
        "explicit_controls": sorted(set(explicit_controls)),
        "selection_filters": [f for f in active_filters if f["column"] in known_vars],
        "target_df": target_df_name or "df",
    }


def parse_sql_code(
    sql: str,
    known_vars: Set[str],
    default_treatment: str,
    default_outcome: str,
) -> Dict[str, Any]:
    """Parse SQL via sqlglot, extracting GROUP BY controls, WHERE filters, and INNER JOIN bias."""
    parsed = sqlglot.parse_one(sql, read="postgres")

    explicit_controls: List[str] = []
    selection_filters: List[Dict[str, Any]] = []
    detected_outcome: Optional[str] = None
    detected_treatment: Optional[str] = None

    # 1. Outcome from aggregate functions (AVG/SUM)
    for agg in parsed.find_all((exp.Avg, exp.Sum)):
        for col in agg.find_all(exp.Column):
            if col.name in known_vars:
                detected_outcome = col.name
                break

    # 2. GROUP BY columns -> stratification controls
    group = parsed.find(exp.Group)
    group_cols: List[str] = []
    if group:
        for col in group.find_all(exp.Column):
            if col.name in known_vars and col.name not in group_cols:
                group_cols.append(col.name)

    if default_treatment in group_cols:
        detected_treatment = default_treatment
    elif group_cols:
        detected_treatment = group_cols[0]

    detected_outcome = detected_outcome or default_outcome
    detected_treatment = detected_treatment or default_treatment
    explicit_controls = [
        c for c in group_cols if c not in (detected_treatment, detected_outcome)
    ]

    # 3. WHERE predicates -> implicit selection filters
    where = parsed.find(exp.Where)
    if where:
        for pred in where.find_all((exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In)):
            col = pred.find(exp.Column)
            if col and col.name in known_vars:
                op_map = {
                    exp.EQ: "==",
                    exp.NEQ: "!=",
                    exp.GT: ">",
                    exp.GTE: ">=",
                    exp.LT: "<",
                    exp.LTE: "<=",
                    exp.In: "in",
                }
                val = None
                lit = pred.find(exp.Literal)
                if lit:
                    val = int(lit.this) if lit.is_int else (float(lit.this) if lit.is_number else lit.this)
                selection_filters.append(
                    {
                        "column": col.name,
                        "op": op_map.get(type(pred), "=="),
                        "value": val,
                        "expr": pred.sql(),
                        "source": "sql_where",
                    }
                )

    # 4. INNER JOIN onto tables whose name or join column matches a known collider/mediator variable
    for join in parsed.find_all(exp.Join):
        side = (join.args.get("side") or "").upper()
        if side in ("LEFT", "RIGHT", "FULL"):
            continue
        tbl = join.this
        tbl_name = tbl.name.lower() if isinstance(tbl, exp.Table) else ""
        matched_var = None
        for v in known_vars:
            if v.lower() == tbl_name or v.lower() in tbl_name or tbl_name in v.lower():
                if v not in (detected_treatment, detected_outcome):
                    matched_var = v
                    break
        if matched_var:
            selection_filters.append(
                {
                    "column": matched_var,
                    "op": "==",
                    "value": 1,
                    "expr": join.sql(),
                    "source": "sql_inner_join",
                }
            )

    return {
        "language": "sql",
        "analysis_kind": "sql.select",
        "treatment": detected_treatment,
        "outcome": detected_outcome,
        "explicit_controls": sorted(set(explicit_controls)),
        "selection_filters": selection_filters,
        "target_df": "table",
    }


def _build_rewrite_code(
    language: str,
    treatment: str,
    outcome: str,
    minimal_controls: Optional[List[str]],
    frontdoor: Optional[Dict[str, Any]],
    iv: Optional[Dict[str, Any]],
    safe_filters: List[Dict[str, Any]],
) -> str:
    """Emit causally valid replacement Python or SQL code."""
    if minimal_controls is not None:
        if language == "sql":
            grp = ", ".join([treatment] + minimal_controls)
            where_clause = ""
            if safe_filters:
                where_clause = "\nWHERE " + " AND ".join(f["expr"] for f in safe_filters)
            return (
                f"-- CausalGate Verified SQL (dropped bias-inducing filters/joins)\n"
                f"SELECT {grp}, AVG({outcome}) AS mean_{outcome}, COUNT(*) AS n\n"
                f"FROM dataset{where_clause}\n"
                f"GROUP BY {grp};"
            )

        rhs = " + ".join([treatment] + minimal_controls)
        prefix = ""
        df_name = "df"
        if safe_filters:
            conds = " & ".join(f"(df['{f['column']}'] {f['op']} {repr(f['value'])})" for f in safe_filters)
            prefix = f"df_subgroup = df[{conds}]  # Valid pre-treatment CATE filter\n"
            df_name = "df_subgroup"
        return (
            f"# CausalGate Verified Python (minimal valid backdoor adjustment set)\n"
            f"import statsmodels.formula.api as smf\n"
            f"{prefix}"
            f'model = smf.ols("{outcome} ~ {rhs}", data={df_name}).fit()\n'
            f'print(model.summary())'
        )

    if frontdoor is not None:
        m = frontdoor["mediator"]
        return (
            f"# CausalGate Front-Door Fallback via mediator '{m}'\n"
            f"# Assumption: {frontdoor['assumptions']}\n"
            f"import statsmodels.formula.api as smf\n"
            f'stage1 = smf.ols("{m} ~ {treatment}", data=df).fit()\n'
            f'stage2 = smf.ols("{outcome} ~ {m} + {treatment}", data=df).fit()\n'
            f'ate_frontdoor = stage1.params["{treatment}"] * stage2.params["{m}"]'
        )

    if iv is not None:
        inst = iv["instrument"]
        z_terms = iv.get("conditioning_set", [])
        z_rhs = (" + " + " + ".join(z_terms)) if z_terms else ""
        return (
            f"# CausalGate 2SLS Instrumental Variable Fallback via '{inst}'\n"
            f"# Assumption: {iv['assumptions']}\n"
            f"import statsmodels.formula.api as smf\n"
            f'first_stage = smf.ols("{treatment} ~ {inst}{z_rhs}", data=df).fit()\n'
            f'df["{treatment}_hat"] = first_stage.fittedvalues\n'
            f'second_stage = smf.ols("{outcome} ~ {treatment}_hat{z_rhs}", data=df).fit()'
        )

    return (
        "# CausalGate ABSTENTION: Causal effect is NOT identifiable via backdoor, "
        "front-door, or single-IV due to unmeasured confounding. Do not report a causal estimate."
    )


def audit_analysis_code(
    engine: CausalEngine,
    code: str,
    dataset_id: str,
    language: str = "auto",
    treatment: str = "",
    outcome: str = "",
) -> Dict[str, Any]:
    """Parse Python or SQL code, verify against Relate DAG, distinguish CATE vs. collider filters, and rewrite."""
    ds_rows = engine.store.query(
        "MATCH (d:Dataset {id: $id}) RETURN d.default_treatment AS trt, "
        "d.default_outcome AS out, d.csv_file AS csv_file, d.true_effect AS true_effect",
        {"id": dataset_id},
    )
    if not ds_rows:
        raise ValueError(f"Unknown dataset_id '{dataset_id}' in Relate store.")
    ds_meta = ds_rows[0]

    known_vars = {
        v["name"] for v in engine.get_variables(dataset_id, observed_only=True)
    }
    def_trt = treatment or ds_meta["trt"]
    def_out = outcome or ds_meta["out"]

    lang = language.lower().strip()
    if lang == "auto":
        stripped = code.strip().upper()
        lang = "sql" if stripped.startswith(("SELECT", "WITH")) else "python"

    parsed = (
        parse_sql_code(code, known_vars, def_trt, def_out)
        if lang == "sql"
        else parse_python_code(code, known_vars, def_trt, def_out)
    )

    trt = treatment or parsed["treatment"]
    out = outcome or parsed["outcome"]
    explicit_controls: List[str] = parsed["explicit_controls"]
    selection_filters: List[Dict[str, Any]] = parsed["selection_filters"]
    filter_cols = [f["column"] for f in selection_filters]

    all_conditioned = sorted(set(explicit_controls + filter_cols))
    verdict = engine.verify_adjustment_set(dataset_id, trt, out, all_conditioned)

    # Classify each selection filter: valid pre-treatment CATE vs. bias-inducing collider/mediator
    safe_filters: List[Dict[str, Any]] = []
    blocked_filters: List[Dict[str, Any]] = []
    cate_notes: List[str] = []

    for f in selection_filters:
        col = f["column"]
        # Test whether conditioning on this filter column alone (or alongside valid controls) is safe
        is_forb = col in verdict.forbidden_controls
        in_bias_path = any(col in p for p in verdict.opened_bias_paths)
        if verdict.valid:
            safe_filters.append(f)
            cate_notes.append(
                f"Selection filter '{f['expr']}' on '{col}' is causally safe "
                f"(valid pre-treatment covariate; estimates subgroup CATE without opening bias paths)."
            )
        elif is_forb or in_bias_path:
            blocked_filters.append(f)
        else:
            # Check individually with minimal valid controls to see if this specific filter is safe
            base = verdict.minimal_valid_controls or []
            ok_with_f, _, _ = engine.is_valid_adjustment_set(
                dataset_id, trt, out, list(set(base + [col]))
            )
            if ok_with_f:
                safe_filters.append(f)
                cate_notes.append(
                    f"Selection filter '{f['expr']}' on '{col}' is a safe pre-treatment subgroup filter."
                )
            else:
                blocked_filters.append(f)

    rewritten_code = None
    if not verdict.valid:
        rewritten_code = _build_rewrite_code(
            language=lang,
            treatment=trt,
            outcome=out,
            minimal_controls=verdict.minimal_valid_controls,
            frontdoor=verdict.frontdoor_fallback,
            iv=verdict.iv_fallback,
            safe_filters=safe_filters,
        )

    # Optional live empirical sign-flip comparison when bundled CSV exists
    empirical_comparison = None
    csv_rel = ds_meta.get("csv_file") or ""
    csv_path = ROOT / csv_rel if csv_rel else None
    if csv_path and csv_path.is_file():
        proposed_est = estimate_ols_effect(
            csv_path,
            trt,
            out,
            controls=explicit_controls,
            selection_filters=selection_filters,
        )
        repaired_est = None
        if verdict.minimal_valid_controls is not None:
            repaired_est = estimate_ols_effect(
                csv_path,
                trt,
                out,
                controls=verdict.minimal_valid_controls,
                selection_filters=safe_filters,
            )
        elif verdict.frontdoor_fallback is not None:
            repaired_est = estimate_frontdoor_linear(
                csv_path, trt, verdict.frontdoor_fallback["mediator"], out
            )
        empirical_comparison = {
            "true_effect_reference": ds_meta.get("true_effect"),
            "proposed_code_estimate": proposed_est,
            "repaired_code_estimate": repaired_est,
            "sign_flipped": (
                repaired_est is not None
                and "estimate" in proposed_est
                and "estimate" in repaired_est
                and (proposed_est["estimate"] * repaired_est["estimate"] < 0)
            ),
        }

    return {
        "status": "ALLOWED" if verdict.valid else "BLOCKED",
        "dataset_id": dataset_id,
        "language": lang,
        "analysis_kind": parsed["analysis_kind"],
        "treatment": trt,
        "outcome": out,
        "explicit_controls": explicit_controls,
        "selection_filters_detected": selection_filters,
        "blocked_selection_filters": blocked_filters,
        "safe_cate_filters": safe_filters,
        "cate_notes": cate_notes,
        "verdict": verdict.to_dict(),
        "rewritten_code": rewritten_code,
        "empirical_comparison": empirical_comparison,
    }
