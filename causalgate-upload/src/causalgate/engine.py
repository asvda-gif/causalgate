"""Core Relate Cypher causal-verification, identification, and stress-test engine."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .cypher_loader import load_query
from .db import RelateStore, run_query


def _uid(dataset_id: str, var_name: str) -> str:
    return f"{dataset_id}:{var_name}"


def _format_witness(path_nodes: List[str], directed_edges: List[List[str]]) -> str:
    """Render an exact oriented causal path like 'X -> H <- U -> Y'."""
    if not path_nodes:
        return ""
    if len(path_nodes) == 1:
        return path_nodes[0]
    parts = [path_nodes[0]]
    for i, (src, dst) in enumerate(directed_edges):
        a, b = path_nodes[i], path_nodes[i + 1]
        if src == a and dst == b:
            parts.append("->")
        elif src == b and dst == a:
            parts.append("<-")
        else:
            parts.append("--")
        parts.append(b)
    return " ".join(parts)


@dataclass
class ActivePathResult:
    is_d_separated: bool
    witness_paths: List[str]
    raw_paths: List[Dict[str, Any]]


@dataclass
class AdjustmentVerdict:
    dataset_id: str
    treatment: str
    outcome: str
    proposed_controls: List[str]
    valid: bool
    reason: str
    forbidden_controls: List[str]
    opened_bias_paths: List[str]
    minimal_valid_controls: Optional[List[str]]
    canonical_adjust_set: Optional[List[str]]
    frontdoor_fallback: Optional[Dict[str, Any]]
    iv_fallback: Optional[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CausalEngine:
    """Deterministic causal verification engine backed by Relate Cypher."""

    def __init__(self, store: RelateStore):
        self.store = store
        self._q_ancestors = load_query("ancestors")
        self._q_causal_nodes = load_query("causal_nodes")
        self._q_descendants = load_query("descendants")
        self._q_bayes_ball = load_query("bayes_ball_step")
        self._q_dir_avoid = load_query("directed_path_avoiding")
        self._q_non_adj = load_query("non_adjacent_observed_pairs")
        self._q_blast = load_query("blast_radius")
        self._q_discover = load_query("discover_context")

    # ------------------------------------------------------------------
    # Graph inspection helpers (accept optional _conn inside worker thread)
    # ------------------------------------------------------------------

    def get_variables(
        self, dataset_id: str, observed_only: bool = False, _conn: Any = None
    ) -> List[Dict[str, Any]]:
        if _conn is None:
            return self.store.run(
                lambda c: self.get_variables(dataset_id, observed_only, _conn=c)
            )
        cypher = (
            "MATCH (v:Variable {dataset_id: $dataset_id}) "
            + ("WHERE v.observed = true " if observed_only else "")
            + "RETURN v.uid AS uid, v.name AS name, v.observed AS observed, "
              "coalesce(v.role, 'covariate') AS role ORDER BY v.name"
        )
        return run_query(_conn, cypher, {"dataset_id": dataset_id})

    def get_edges(self, dataset_id: str, _conn: Any = None) -> List[Tuple[str, str]]:
        if _conn is None:
            return self.store.run(lambda c: self.get_edges(dataset_id, _conn=c))
        rows = run_query(
            _conn,
            "MATCH (a:Variable {dataset_id: $dataset_id})-[:CAUSES]->(b:Variable {dataset_id: $dataset_id}) "
            "RETURN a.name AS src, b.name AS dst ORDER BY src, dst",
            {"dataset_id": dataset_id},
        )
        return [(r["src"], r["dst"]) for r in rows]

    def _ancestors(
        self,
        dataset_id: str,
        target_uids: Sequence[str],
        exclude_out_uid: str = "",
        exclude_in_uid: str = "",
        pbd_x_uid: str = "",
        pbd_causal_uids: Sequence[str] = (),
        _conn: Any = None,
    ) -> List[Dict[str, Any]]:
        if not target_uids:
            return []
        return run_query(
            _conn,
            self._q_ancestors,
            {
                "dataset_id": dataset_id,
                "target_uids": list(target_uids),
                "exclude_out_uid": exclude_out_uid,
                "exclude_in_uid": exclude_in_uid,
                "pbd_x_uid": pbd_x_uid,
                "pbd_causal_uids": list(pbd_causal_uids),
            },
        )

    def _descendants(
        self, dataset_id: str, source_uids: Sequence[str], _conn: Any
    ) -> List[Dict[str, Any]]:
        if not source_uids:
            return []
        return run_query(
            _conn,
            self._q_descendants,
            {"dataset_id": dataset_id, "source_uids": list(source_uids)},
        )

    def _causal_and_forbidden(
        self, dataset_id: str, x_uid: str, y_uid: str, _conn: Any
    ) -> Tuple[Set[str], Set[str]]:
        causal_rows = run_query(
            _conn,
            self._q_causal_nodes,
            {"dataset_id": dataset_id, "x_uid": x_uid, "y_uid": y_uid},
        )
        causal_uids = {r["uid"] for r in causal_rows}
        if not causal_uids:
            return set(), set()
        forb_rows = self._descendants(dataset_id, list(causal_uids), _conn=_conn)
        forbidden_uids = {r["uid"] for r in forb_rows}
        return causal_uids, forbidden_uids

    # ------------------------------------------------------------------
    # Core O(|V| + |E|) Cypher Bayes-Ball d-Separation Primitive
    # ------------------------------------------------------------------

    def check_d_separation(
        self,
        dataset_id: str,
        x: str,
        y: str,
        z: Sequence[str] = (),
        exclude_out: Optional[str] = None,
        exclude_in: Optional[str] = None,
        pbd_x: Optional[str] = None,
        pbd_causal_uids: Sequence[str] = (),
        limit: int = 1,
        _conn: Any = None,
    ) -> ActivePathResult:
        """Check whether X _||_ Y | Z using exact 1-hop Cypher Bayes-Ball traversal."""
        if _conn is None:
            return self.store.run(
                lambda c: self.check_d_separation(
                    dataset_id,
                    x,
                    y,
                    z,
                    exclude_out=exclude_out,
                    exclude_in=exclude_in,
                    pbd_x=pbd_x,
                    pbd_causal_uids=pbd_causal_uids,
                    limit=limit,
                    _conn=c,
                )
            )

        x_uid = _uid(dataset_id, x)
        y_uid = _uid(dataset_id, y)
        z_uids = [_uid(dataset_id, v) for v in z if v not in (x, y)]
        z_uid_set = set(z_uids)
        exclude_out_uid = _uid(dataset_id, exclude_out) if exclude_out else ""
        exclude_in_uid = _uid(dataset_id, exclude_in) if exclude_in else ""
        pbd_x_uid = _uid(dataset_id, pbd_x) if pbd_x else ""

        # Step 1: Compute Z U Anc(Z) in the exact target graph (G, G_under_X, or G_pbd)
        anc_rows = self._ancestors(
            dataset_id=dataset_id,
            target_uids=z_uids,
            exclude_out_uid=exclude_out_uid,
            exclude_in_uid=exclude_in_uid,
            pbd_x_uid=pbd_x_uid,
            pbd_causal_uids=pbd_causal_uids,
            _conn=_conn,
        )
        z_anc_uids = [r["uid"] for r in anc_rows]

        # Step 2: 1-hop Cypher Bayes-Ball BFS (polynomial, zero path explosion)
        visited: Set[Tuple[str, str]] = {(x_uid, "UP"), (x_uid, "DOWN")}
        # parent[(uid, dir)] = (prev_uid, prev_dir, prev_name, cur_name, edge_src, edge_dst)
        parent: Dict[Tuple[str, str], Tuple[str, str, str, str, str, str]] = {}

        up_frontier: List[str] = [x_uid]
        down_frontier: List[str] = []
        raw_paths: List[Dict[str, Any]] = []
        witnesses: List[str] = []
        seen_witnesses: Set[str] = set()

        def _reconstruct(
            from_uid: str,
            from_dir: str,
            from_name: str,
            to_uid: str,
            to_name: str,
            edge_src: str,
            edge_dst: str,
        ) -> Dict[str, Any]:
            nodes_rev = [to_name, from_name]
            uids_rev = [to_uid, from_uid]
            edges_rev = [[edge_src, edge_dst]]
            cur = (from_uid, from_dir)
            guard = 0
            while cur in parent and guard < 64:
                guard += 1
                p_uid, p_dir, p_name, _, e_src, e_dst = parent[cur]
                nodes_rev.append(p_name)
                uids_rev.append(p_uid)
                edges_rev.append([e_src, e_dst])
                cur = (p_uid, p_dir)
            nodes_rev.reverse()
            uids_rev.reverse()
            edges_rev.reverse()
            return {
                "path_nodes": nodes_rev,
                "path_uids": uids_rev,
                "directed_edges": edges_rev,
            }

        while (up_frontier or down_frontier) and len(witnesses) < int(limit):
            up_set = set(up_frontier)
            rows = run_query(
                _conn,
                self._q_bayes_ball,
                {
                    "dataset_id": dataset_id,
                    "up_uids": up_frontier,
                    "down_uids": down_frontier,
                    "z_uids": z_uids,
                    "z_anc_uids": z_anc_uids,
                    "exclude_out_uid": exclude_out_uid,
                    "exclude_in_uid": exclude_in_uid,
                    "pbd_x_uid": pbd_x_uid,
                    "pbd_causal_uids": list(pbd_causal_uids),
                },
            )

            next_up: List[str] = []
            next_down: List[str] = []

            for r in rows:
                f_uid = r["from_uid"]
                f_name = r["from_name"]
                t_uid = r["to_uid"]
                t_name = r["to_name"]
                n_dir = r["next_dir"]
                e_src = r["edge_src"]
                e_dst = r["edge_dst"]

                # Determine which active direction at f_uid authorized this step
                f_dir = "UP" if (f_uid in up_set and f_uid not in z_uid_set) else "DOWN"

                if t_uid == y_uid:
                    path_obj = _reconstruct(f_uid, f_dir, f_name, t_uid, t_name, e_src, e_dst)
                    w_str = _format_witness(path_obj["path_nodes"], path_obj["directed_edges"])
                    if w_str not in seen_witnesses:
                        seen_witnesses.add(w_str)
                        witnesses.append(w_str)
                        raw_paths.append(path_obj)
                        if len(witnesses) >= int(limit):
                            break
                    continue

                state = (t_uid, n_dir)
                if state not in visited:
                    visited.add(state)
                    parent[state] = (f_uid, f_dir, f_name, t_name, e_src, e_dst)
                    if n_dir == "UP":
                        next_up.append(t_uid)
                    else:
                        next_down.append(t_uid)

            up_frontier = next_up
            down_frontier = next_down

        return ActivePathResult(
            is_d_separated=(len(witnesses) == 0),
            witness_paths=witnesses,
            raw_paths=raw_paths,
        )

    # ------------------------------------------------------------------
    # Proper Backdoor Validity + Polynomial Canonical Adjust(X, Y, G)
    # ------------------------------------------------------------------

    def is_valid_adjustment_set(
        self,
        dataset_id: str,
        treatment: str,
        outcome: str,
        controls: Sequence[str],
        witness_limit: int = 1,
        _conn: Any = None,
    ) -> Tuple[bool, List[str], List[str]]:
        """Exact Shpitser/Perkovic adjustment criterion via Proper Backdoor Graph."""
        if _conn is None:
            return self.store.run(
                lambda c: self.is_valid_adjustment_set(
                    dataset_id, treatment, outcome, controls, witness_limit, _conn=c
                )
            )

        x_uid = _uid(dataset_id, treatment)
        y_uid = _uid(dataset_id, outcome)
        causal_uids, forbidden_uids = self._causal_and_forbidden(
            dataset_id, x_uid, y_uid, _conn=_conn
        )

        obs_vars = {
            v["name"]
            for v in self.get_variables(dataset_id, observed_only=True, _conn=_conn)
        }
        forbidden_names = [
            c
            for c in controls
            if _uid(dataset_id, c) in forbidden_uids
            or c in (treatment, outcome)
            or c not in obs_vars
        ]

        pbd_check = self.check_d_separation(
            dataset_id=dataset_id,
            x=treatment,
            y=outcome,
            z=[c for c in controls if c not in (treatment, outcome)],
            pbd_x=treatment,
            pbd_causal_uids=list(causal_uids),
            limit=witness_limit,
            _conn=_conn,
        )

        valid = (len(forbidden_names) == 0) and pbd_check.is_d_separated
        return valid, forbidden_names, pbd_check.witness_paths

    def find_minimal_adjustment_set(
        self, dataset_id: str, treatment: str, outcome: str, _conn: Any = None
    ) -> Tuple[Optional[List[str]], Optional[List[str]]]:
        """Polynomial-time canonical Adjust(X, Y, G) + dual-order fixed-point pruning."""
        if _conn is None:
            return self.store.run(
                lambda c: self.find_minimal_adjustment_set(
                    dataset_id, treatment, outcome, _conn=c
                )
            )

        x_uid = _uid(dataset_id, treatment)
        y_uid = _uid(dataset_id, outcome)
        causal_uids, forbidden_uids = self._causal_and_forbidden(
            dataset_id, x_uid, y_uid, _conn=_conn
        )

        anc_xy = self._ancestors(dataset_id, [x_uid, y_uid], _conn=_conn)
        canonical = sorted(
            {
                r["name"]
                for r in anc_xy
                if r["observed"]
                and r["uid"] not in forbidden_uids
                and r["uid"] not in (x_uid, y_uid)
            }
        )

        empty_ok, _, _ = self.is_valid_adjustment_set(
            dataset_id, treatment, outcome, [], witness_limit=1, _conn=_conn
        )
        if empty_ok:
            return [], canonical

        canon_ok, _, _ = self.is_valid_adjustment_set(
            dataset_id, treatment, outcome, canonical, witness_limit=1, _conn=_conn
        )
        if not canon_ok:
            return None, None

        def _prune(order: List[str]) -> List[str]:
            current = list(canonical)
            changed = True
            while changed:
                changed = False
                for node in order:
                    if node not in current:
                        continue
                    trial = [v for v in current if v != node]
                    ok, _, _ = self.is_valid_adjustment_set(
                        dataset_id, treatment, outcome, trial, witness_limit=1, _conn=_conn
                    )
                    if ok:
                        current = trial
                        changed = True
            return sorted(current)

        cand_fwd = _prune(list(canonical))
        cand_rev = _prune(list(reversed(canonical)))
        best = cand_fwd if len(cand_fwd) <= len(cand_rev) else cand_rev
        return best, canonical

    # ------------------------------------------------------------------
    # Formal 3-Condition Front-Door & Conditional IV Fallbacks
    # ------------------------------------------------------------------

    def find_frontdoor_fallback(
        self, dataset_id: str, treatment: str, outcome: str, _conn: Any = None
    ) -> Optional[Dict[str, Any]]:
        """Check Pearl's full 3-condition Front-Door criterion for single observed mediators."""
        if _conn is None:
            return self.store.run(
                lambda c: self.find_frontdoor_fallback(
                    dataset_id, treatment, outcome, _conn=c
                )
            )

        x_uid = _uid(dataset_id, treatment)
        y_uid = _uid(dataset_id, outcome)
        causal_rows = run_query(
            _conn,
            self._q_causal_nodes,
            {"dataset_id": dataset_id, "x_uid": x_uid, "y_uid": y_uid},
        )
        obs_vars = {
            v["name"]
            for v in self.get_variables(dataset_id, observed_only=True, _conn=_conn)
        }
        candidates = [
            r["name"]
            for r in causal_rows
            if r["name"] != outcome and r["name"] in obs_vars
        ]

        for m in candidates:
            m_uid = _uid(dataset_id, m)
            unblocked_dir = run_query(
                _conn,
                self._q_dir_avoid,
                {"x_uid": x_uid, "y_uid": y_uid, "avoid_uids": [m_uid]},
            )
            if unblocked_dir:
                continue

            c2_ok, _, _ = self.is_valid_adjustment_set(
                dataset_id, treatment, m, [], witness_limit=1, _conn=_conn
            )
            if not c2_ok:
                continue

            c3_ok, _, _ = self.is_valid_adjustment_set(
                dataset_id, m, outcome, [treatment], witness_limit=1, _conn=_conn
            )
            if c3_ok:
                return {
                    "strategy": "front_door",
                    "mediator": m,
                    "assumptions": (
                        "Nonparametric Front-Door adjustment holds under positivity "
                        "P(M|X) > 0; a linear two-stage product estimator (beta_XM * beta_MY|X) "
                        "additionally assumes linear additive structural equations."
                    ),
                }
        return None

    def find_iv_fallback(
        self, dataset_id: str, treatment: str, outcome: str, _conn: Any = None
    ) -> Optional[Dict[str, Any]]:
        """Check unified conditional Instrumental Variable conditions in G and G_under_X."""
        if _conn is None:
            return self.store.run(
                lambda c: self.find_iv_fallback(dataset_id, treatment, outcome, _conn=c)
            )

        x_uid = _uid(dataset_id, treatment)
        y_uid = _uid(dataset_id, outcome)
        desc_x = {
            r["name"]
            for r in self._descendants(dataset_id, [x_uid], _conn=_conn)
        }
        obs_vars = [
            v["name"]
            for v in self.get_variables(dataset_id, observed_only=True, _conn=_conn)
        ]

        candidates = [
            v for v in obs_vars if v not in desc_x and v not in (treatment, outcome)
        ]

        for inst in candidates:
            anc_iy = self._ancestors(
                dataset_id, [_uid(dataset_id, inst), y_uid], _conn=_conn
            )
            z_pool = sorted(
                {
                    r["name"]
                    for r in anc_iy
                    if r["observed"]
                    and r["name"] not in desc_x
                    and r["name"] not in (inst, treatment, outcome)
                }
            )
            z_trials: List[List[str]] = [[]]
            if z_pool:
                z_trials.append(z_pool)
                for single_z in z_pool:
                    if [single_z] not in z_trials:
                        z_trials.append([single_z])

            for z_set in z_trials:
                rel = self.check_d_separation(
                    dataset_id, inst, treatment, z_set, limit=1, _conn=_conn
                )
                if rel.is_d_separated:
                    continue

                excl = self.check_d_separation(
                    dataset_id,
                    inst,
                    outcome,
                    z_set,
                    exclude_out=treatment,
                    limit=1,
                    _conn=_conn,
                )
                if excl.is_d_separated:
                    return {
                        "strategy": "instrumental_variable",
                        "instrument": inst,
                        "conditioning_set": z_set,
                        "assumptions": (
                            "2SLS point identification requires linear/homogeneous effects, "
                            "or LATE monotonicity (no defiers) for binary treatment."
                        ),
                    }
        return None

    # ------------------------------------------------------------------
    # Full Public Verification Entry Point
    # ------------------------------------------------------------------

    def verify_adjustment_set(
        self,
        dataset_id: str,
        treatment: str,
        outcome: str,
        controls: Sequence[str],
        witness_limit: int = 5,
        _conn: Any = None,
    ) -> AdjustmentVerdict:
        if _conn is None:
            return self.store.run(
                lambda c: self.verify_adjustment_set(
                    dataset_id, treatment, outcome, controls, witness_limit, _conn=c
                )
            )

        clean_controls = sorted(set(controls))
        valid, forbidden, bias_paths = self.is_valid_adjustment_set(
            dataset_id,
            treatment,
            outcome,
            clean_controls,
            witness_limit=witness_limit,
            _conn=_conn,
        )
        minimal, canonical = self.find_minimal_adjustment_set(
            dataset_id, treatment, outcome, _conn=_conn
        )

        frontdoor = None
        iv = None
        if minimal is None:
            frontdoor = self.find_frontdoor_fallback(
                dataset_id, treatment, outcome, _conn=_conn
            )
            if frontdoor is None:
                iv = self.find_iv_fallback(
                    dataset_id, treatment, outcome, _conn=_conn
                )

        if valid:
            reason = (
                "VALID: Conditioning set blocks all non-causal paths and contains "
                "no post-treatment mediators or opened colliders."
            )
        else:
            parts = []
            if forbidden:
                parts.append(
                    f"Forbidden post-treatment/mediator/invalid controls: {forbidden}"
                )
            if bias_paths:
                parts.append(
                    f"Opened non-causal bias path(s): {bias_paths[:3]}"
                )
            if minimal is None and frontdoor is not None:
                parts.append(
                    f"No valid backdoor set exists, but Front-Door identification "
                    f"succeeds via mediator '{frontdoor['mediator']}'."
                )
            elif minimal is None and iv is not None:
                parts.append(
                    f"No valid backdoor set exists, but Instrumental Variable "
                    f"identification succeeds via '{iv['instrument']}'."
                )
            elif minimal is None:
                parts.append(
                    "Unidentifiable via backdoor, front-door, or single-IV due to latent confounding."
                )
            reason = "BLOCKED: " + " | ".join(parts)

        return AdjustmentVerdict(
            dataset_id=dataset_id,
            treatment=treatment,
            outcome=outcome,
            proposed_controls=clean_controls,
            valid=valid,
            reason=reason,
            forbidden_controls=forbidden,
            opened_bias_paths=bias_paths,
            minimal_valid_controls=minimal,
            canonical_adjust_set=canonical,
            frontdoor_fallback=frontdoor,
            iv_fallback=iv,
        )

    # ------------------------------------------------------------------
    # Transactional Stress Testing (ACID Rollback Confounder + Edge Flip)
    # ------------------------------------------------------------------

    def stress_test_dag(
        self,
        dataset_id: str,
        treatment: str,
        outcome: str,
        controls: Sequence[str],
    ) -> Dict[str, Any]:
        """Inject unobserved confounders & flip edges inside ACID rollback transactions."""
        baseline = self.verify_adjustment_set(dataset_id, treatment, outcome, controls)
        obs_vars = [v["name"] for v in self.get_variables(dataset_id, observed_only=True)]
        edges = self.get_edges(dataset_id)

        edge_flips: List[Dict[str, Any]] = []
        for src, dst in edges:
            def _test_flip(conn: Any, s: str = src, d: str = dst) -> Dict[str, Any]:
                s_uid, d_uid = _uid(dataset_id, s), _uid(dataset_id, d)
                run_query(
                    conn,
                    "MATCH (a:Variable {uid: $s})-[r:CAUSES]->(b:Variable {uid: $d}) DELETE r",
                    {"s": s_uid, "d": d_uid},
                )
                cyc = run_query(
                    conn,
                    "MATCH p = (a:Variable {uid: $s})-[:CAUSES*1..12]->(b:Variable {uid: $d}) "
                    "RETURN [n IN nodes(p) | n.name] AS path LIMIT 1",
                    {"s": s_uid, "d": d_uid},
                )
                if cyc:
                    return {
                        "original_edge": f"{s} -> {d}",
                        "flipped_edge": f"{d} -> {s}",
                        "acyclic": False,
                        "breaks_validity": False,
                        "note": "Reversal impossible (creates directed cycle).",
                    }
                run_query(
                    conn,
                    "MATCH (a:Variable {uid: $d}), (b:Variable {uid: $s}) CREATE (a)-[:CAUSES]->(b)",
                    {"s": s_uid, "d": d_uid},
                )
                v_after = self.verify_adjustment_set(
                    dataset_id, treatment, outcome, controls, witness_limit=1, _conn=conn
                )
                return {
                    "original_edge": f"{s} -> {d}",
                    "flipped_edge": f"{d} -> {s}",
                    "acyclic": True,
                    "still_valid": v_after.valid,
                    "breaks_validity": baseline.valid and not v_after.valid,
                    "witness": v_after.opened_bias_paths[:1],
                    "forbidden": v_after.forbidden_controls,
                }

            edge_flips.append(self.store.run_in_rollback_tx(_test_flip))

        confounder_pairs: List[Tuple[str, str]] = [(treatment, outcome)]
        for c in controls:
            if c not in (treatment, outcome):
                confounder_pairs.append((treatment, c))
                confounder_pairs.append((c, outcome))
        for v in obs_vars:
            if v not in (treatment, outcome) and v not in controls:
                confounder_pairs.append((v, outcome))

        seen_pairs: Set[Tuple[str, str]] = set()
        unique_pairs: List[Tuple[str, str]] = []
        for a, b in confounder_pairs:
            key = tuple(sorted((a, b)))
            if key not in seen_pairs and a != b:
                seen_pairs.add(key)
                unique_pairs.append((a, b))

        confounder_hits: List[Dict[str, Any]] = []
        for idx, (a, b) in enumerate(unique_pairs):
            def _test_latent(
                conn: Any, va: str = a, vb: str = b, i: int = idx
            ) -> Dict[str, Any]:
                u_name = f"U_hyp_{i}"
                u_uid = _uid(dataset_id, u_name)
                run_query(
                    conn,
                    "MATCH (a:Variable {uid: $a_uid}), (b:Variable {uid: $b_uid}) "
                    "CREATE (u:Variable {uid: $u_uid, dataset_id: $ds, name: $u_name, observed: false, is_latent: true}) "
                    "CREATE (u)-[:CAUSES]->(a), (u)-[:CAUSES]->(b)",
                    {
                        "a_uid": _uid(dataset_id, va),
                        "b_uid": _uid(dataset_id, vb),
                        "u_uid": u_uid,
                        "ds": dataset_id,
                        "u_name": u_name,
                    },
                )
                v_after = self.verify_adjustment_set(
                    dataset_id, treatment, outcome, controls, witness_limit=1, _conn=conn
                )
                return {
                    "injected_confounder": f"{va} <- {u_name} -> {vb}",
                    "still_valid": v_after.valid,
                    "breaks_validity": baseline.valid and not v_after.valid,
                    "witness": v_after.opened_bias_paths[:1],
                }

            confounder_hits.append(self.store.run_in_rollback_tx(_test_latent))

        breaking_flips = [f for f in edge_flips if f.get("breaks_validity")]
        breaking_latents = [c for c in confounder_hits if c.get("breaks_validity")]

        if not baseline.valid:
            fragility_label = "ALREADY_INVALID"
        elif len(breaking_flips) == 0 and len(breaking_latents) <= 1:
            fragility_label = "LOW_FRAGILITY"
        elif len(breaking_flips) <= 2:
            fragility_label = "MODERATE_FRAGILITY"
        else:
            fragility_label = "HIGH_FRAGILITY"

        return {
            "dataset_id": dataset_id,
            "baseline_valid": baseline.valid,
            "fragility_rating": fragility_label,
            "breaking_edge_flips_count": len(breaking_flips),
            "breaking_latent_confounders_count": len(breaking_latents),
            "breaking_edge_flips": breaking_flips,
            "breaking_latent_confounders": breaking_latents,
            "all_edge_flips": edge_flips,
        }

    # ------------------------------------------------------------------
    # Transactional :AuditRecord Decision Blast Radius
    # ------------------------------------------------------------------

    def stage_dag_revision(
        self,
        dataset_id: str,
        add_edges: Sequence[Tuple[str, str]] = (),
        remove_edges: Sequence[Tuple[str, str]] = (),
        commit: bool = False,
    ) -> Dict[str, Any]:
        """Stage DAG edge edits inside a Relate transaction and compute AuditRecord Blast Radius."""

        def _evaluate(conn: Any) -> Dict[str, Any]:
            audits = run_query(conn, self._q_blast, {"dataset_id": dataset_id})

            before_map: Dict[str, bool] = {}
            for a in audits:
                v = self.verify_adjustment_set(
                    dataset_id,
                    a["treatment"],
                    a["outcome"],
                    a["controls"],
                    witness_limit=1,
                    _conn=conn,
                )
                before_map[a["audit_id"]] = v.valid

            for src, dst in remove_edges:
                run_query(
                    conn,
                    "MATCH (a:Variable {uid: $s})-[r:CAUSES]->(b:Variable {uid: $d}) DELETE r",
                    {"s": _uid(dataset_id, src), "d": _uid(dataset_id, dst)},
                )

            for src, dst in add_edges:
                s_uid, d_uid = _uid(dataset_id, src), _uid(dataset_id, dst)
                cyc = run_query(
                    conn,
                    "MATCH p = (a:Variable {uid: $d})-[:CAUSES*1..12]->(b:Variable {uid: $s}) "
                    "RETURN [n IN nodes(p) | n.name] AS path LIMIT 1",
                    {"s": s_uid, "d": d_uid},
                )
                if cyc:
                    raise ValueError(
                        f"Staged edge {src} -> {dst} creates a cycle via {cyc[0]['path']}"
                    )
                run_query(
                    conn,
                    "MATCH (a:Variable {uid: $s}), (b:Variable {uid: $d}) MERGE (a)-[:CAUSES]->(b)",
                    {"s": s_uid, "d": d_uid},
                )

            newly_broken: List[Dict[str, Any]] = []
            newly_repaired: List[Dict[str, Any]] = []
            unchanged: List[Dict[str, Any]] = []

            for a in audits:
                v_after = self.verify_adjustment_set(
                    dataset_id,
                    a["treatment"],
                    a["outcome"],
                    a["controls"],
                    witness_limit=2,
                    _conn=conn,
                )
                was_valid = before_map[a["audit_id"]]
                entry = {
                    "audit_id": a["audit_id"],
                    "script_path": a["script_path"],
                    "commit_sha": a["commit_sha"],
                    "treatment": a["treatment"],
                    "outcome": a["outcome"],
                    "controls": a["controls"],
                    "was_valid": was_valid,
                    "now_valid": v_after.valid,
                    "new_bias_paths": v_after.opened_bias_paths,
                    "new_minimal_controls": v_after.minimal_valid_controls,
                }
                if was_valid and not v_after.valid:
                    newly_broken.append(entry)
                elif not was_valid and v_after.valid:
                    newly_repaired.append(entry)
                else:
                    unchanged.append(entry)

            return {
                "dataset_id": dataset_id,
                "committed": commit,
                "add_edges": [f"{s} -> {d}" for s, d in add_edges],
                "remove_edges": [f"{s} -> {d}" for s, d in remove_edges],
                "total_audits_checked": len(audits),
                "newly_broken_count": len(newly_broken),
                "newly_repaired_count": len(newly_repaired),
                "newly_broken": newly_broken,
                "newly_repaired": newly_repaired,
                "unchanged": unchanged,
            }

        if commit:
            return self.store.run_in_commit_tx(_evaluate)
        return self.store.run_in_rollback_tx(_evaluate)

    # ------------------------------------------------------------------
    # Implied Conditional Independencies (Observed Separating Sets Only)
    # ------------------------------------------------------------------

    def enumerate_testable_independencies(
        self, dataset_id: str, _conn: Any = None
    ) -> Dict[str, Any]:
        """Enumerate implied conditional independencies X _||_ Y | Z with observed Z."""
        if _conn is None:
            return self.store.run(
                lambda c: self.enumerate_testable_independencies(dataset_id, _conn=c)
            )

        pairs = run_query(_conn, self._q_non_adj, {"dataset_id": dataset_id})
        obs_names = [
            v["name"]
            for v in self.get_variables(dataset_id, observed_only=True, _conn=_conn)
        ]

        testable: List[Dict[str, Any]] = []
        untestable_pairs: List[Tuple[str, str]] = []

        for pair in pairs:
            a, b = pair["a_name"], pair["b_name"]
            a_uid, b_uid = pair["a_uid"], pair["b_uid"]

            anc_rows = self._ancestors(dataset_id, [a_uid, b_uid], _conn=_conn)
            cand_z = sorted(
                {
                    r["name"]
                    for r in anc_rows
                    if r["observed"] and r["name"] not in (a, b)
                }
            )

            sep_z: Optional[List[str]] = None
            if self.check_d_separation(dataset_id, a, b, [], limit=1, _conn=_conn).is_d_separated:
                sep_z = []
            elif self.check_d_separation(dataset_id, a, b, cand_z, limit=1, _conn=_conn).is_d_separated:
                cur = list(cand_z)
                for node in list(cand_z):
                    trial = [v for v in cur if v != node]
                    if self.check_d_separation(dataset_id, a, b, trial, limit=1, _conn=_conn).is_d_separated:
                        cur = trial
                sep_z = sorted(cur)
            else:
                all_other = [v for v in obs_names if v not in (a, b)]
                if self.check_d_separation(dataset_id, a, b, all_other, limit=1, _conn=_conn).is_d_separated:
                    sep_z = all_other

            if sep_z is not None:
                testable.append({"x": a, "y": b, "z": sep_z})
            else:
                untestable_pairs.append((a, b))

        return {
            "dataset_id": dataset_id,
            "testable_claims": testable,
            "untestable_due_to_latents": untestable_pairs,
        }

    # ------------------------------------------------------------------
    # Native Relate SEARCH Discovery
    # ------------------------------------------------------------------

    def discover_causal_context(
        self, query_text: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Query Relate's native FULLTEXT INDEX via the Cypher 25 SEARCH clause."""
        return self.store.query(
            self._q_discover, {"query": query_text.strip(), "limit": int(limit)}
        )