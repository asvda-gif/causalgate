"""Independent NetworkX oracle verification suite for CausalGate v3.1."""

from __future__ import annotations

from pathlib import Path
import random
import shutil
import networkx as nx
import pytest

from causalgate.db import RelateStore, run_query
from causalgate.engine import CausalEngine

ROOT = Path(__file__).resolve().parents[1]
COMMITTED_DB = ROOT / "data" / "causalgate.rl"


def _nx_proper_backdoor_valid(
    G: nx.DiGraph,
    x: str,
    y: str,
    z: set[str],
    observed: set[str],
) -> bool:
    """Independent NetworkX reference oracle for Shpitser/Perkovic adjustment criterion."""
    if not z.issubset(observed) or x in z or y in z:
        return False

    desc_x = nx.descendants(G, x)
    anc_y = nx.ancestors(G, y) | {y}
    causal_nodes = desc_x & anc_y

    forbidden: set[str] = set()
    for c in causal_nodes:
        forbidden.add(c)
        forbidden |= nx.descendants(G, c)

    if z & forbidden:
        return False

    G_pbd = G.copy()
    for c in list(causal_nodes):
        if G_pbd.has_edge(x, c):
            G_pbd.remove_edge(x, c)

    return nx.is_d_separator(G_pbd, {x}, {y}, z)


@pytest.fixture()
def temp_engine(tmp_path: Path):
    """Run tests against an isolated copy of data/causalgate.rl so git stays clean."""
    assert COMMITTED_DB.exists(), "Run `python scripts/build_store.py` before pytest."
    db_copy = tmp_path / "causalgate_test.rl"
    shutil.copy2(COMMITTED_DB, db_copy)
    with RelateStore(db_copy) as store:
        yield CausalEngine(store)


# ------------------------------------------------------------------
# 1. Canonical Archetypes & Fallbacks
# ------------------------------------------------------------------


def test_berkson_collider_blocked_and_age_valid(temp_engine: CausalEngine):
    bad = temp_engine.verify_adjustment_set(
        "hospital_berkson", "drug_treatment", "recovery_score", ["age", "hospitalized"]
    )
    assert bad.valid is False
    assert any("hospitalized" in p for p in bad.opened_bias_paths)
    assert bad.minimal_valid_controls == ["age"]

    good = temp_engine.verify_adjustment_set(
        "hospital_berkson", "drug_treatment", "recovery_score", ["age"]
    )
    assert good.valid is True


def test_simpson_confounder_required(temp_engine: CausalEngine):
    naive = temp_engine.verify_adjustment_set(
        "kidney_stones_simpson", "treatment", "recovery", []
    )
    assert naive.valid is False
    assert naive.minimal_valid_controls == ["stone_size"]

    adj = temp_engine.verify_adjustment_set(
        "kidney_stones_simpson", "treatment", "recovery", ["stone_size"]
    )
    assert adj.valid is True


def test_post_treatment_mediator_blocked(temp_engine: CausalEngine):
    bad = temp_engine.verify_adjustment_set(
        "ad_spend_mediator", "ad_spend", "revenue", ["seasonality", "website_clicks"]
    )
    assert bad.valid is False
    assert "website_clicks" in bad.forbidden_controls
    assert bad.minimal_valid_controls == ["seasonality"]


def test_mbias_empty_set_true_negative(temp_engine: CausalEngine):
    valid_empty = temp_engine.verify_adjustment_set(
        "mbias_true_negative", "treatment", "outcome", []
    )
    assert valid_empty.valid is True
    assert valid_empty.minimal_valid_controls == []

    bad_m = temp_engine.verify_adjustment_set(
        "mbias_true_negative", "treatment", "outcome", ["m_collider"]
    )
    assert bad_m.valid is False
    assert any("m_collider" in p for p in bad_m.opened_bias_paths)


def test_butterfly_bias_requires_center_plus_parent(temp_engine: CausalEngine):
    v_empty = temp_engine.verify_adjustment_set(
        "butterfly_bias", "treatment", "outcome", []
    )
    v_center_only = temp_engine.verify_adjustment_set(
        "butterfly_bias", "treatment", "outcome", ["center_m"]
    )
    v_valid = temp_engine.verify_adjustment_set(
        "butterfly_bias", "treatment", "outcome", ["center_m", "u1"]
    )
    assert v_empty.valid is False
    assert v_center_only.valid is False
    assert v_valid.valid is True
    assert v_valid.minimal_valid_controls in (["center_m", "u1"], ["center_m", "u2"])


def test_descendant_of_collider_opens_path(temp_engine: CausalEngine):
    v_empty = temp_engine.verify_adjustment_set(
        "descendant_collider", "treatment", "outcome", []
    )
    v_desc = temp_engine.verify_adjustment_set(
        "descendant_collider", "treatment", "outcome", ["discharge_bill"]
    )
    assert v_empty.valid is True
    assert v_desc.valid is False
    assert any("hospitalized" in p for p in v_desc.opened_bias_paths)


def test_frontdoor_fallback(temp_engine: CausalEngine):
    v = temp_engine.verify_adjustment_set(
        "smoking_frontdoor", "smoking", "lung_cancer_risk", []
    )
    assert v.valid is False
    assert v.minimal_valid_controls is None
    assert v.frontdoor_fallback is not None
    assert v.frontdoor_fallback["mediator"] == "tar_deposits"


def test_conditional_iv_fallback(temp_engine: CausalEngine):
    v = temp_engine.verify_adjustment_set(
        "draft_lottery_iv", "military_service", "earnings", []
    )
    assert v.valid is False
    assert v.minimal_valid_controls is None
    assert v.iv_fallback is not None
    assert v.iv_fallback["instrument"] == "draft_lottery"
    assert v.iv_fallback["conditioning_set"] == ["region"]


# ------------------------------------------------------------------
# 2. ACID Rollback Isolation, Blast Radius & Native SEARCH
# ------------------------------------------------------------------


def test_stress_test_rollback_leaves_zero_artifacts(temp_engine: CausalEngine):
    before_vars = temp_engine.get_variables("hospital_berkson")
    before_edges = temp_engine.get_edges("hospital_berkson")

    report = temp_engine.stress_test_dag(
        "hospital_berkson", "drug_treatment", "recovery_score", ["age"]
    )
    assert report["baseline_valid"] is True
    assert report["breaking_latent_confounders_count"] >= 1

    assert temp_engine.get_variables("hospital_berkson") == before_vars
    assert temp_engine.get_edges("hospital_berkson") == before_edges


def test_transactional_audit_blast_radius(temp_engine: CausalEngine):
    before_edges = temp_engine.get_edges("hospital_berkson")
    blast = temp_engine.stage_dag_revision(
        "hospital_berkson",
        add_edges=[("disease_severity", "drug_treatment")],
        commit=False,
    )
    assert blast["committed"] is False
    assert blast["newly_broken_count"] == 1
    assert blast["newly_broken"][0]["audit_id"] == "audit_hosp_001"
    assert temp_engine.get_edges("hospital_berkson") == before_edges


def test_native_fulltext_search_discovery(temp_engine: CausalEngine):
    hits = temp_engine.discover_causal_context("berkson hospitalized collider", limit=3)
    assert len(hits) >= 1
    assert hits[0]["dataset_id"] == "hospital_berkson"


# ------------------------------------------------------------------
# 3. 200 Randomized DAGs Cross-Checked Against NetworkX Oracle
# ------------------------------------------------------------------


@pytest.mark.parametrize("seed", list(range(200)))
def test_random_dag_oracle_equivalence(seed: int):
    rng = random.Random(seed)
    n_nodes = rng.randint(4, 9)
    names = [f"v{i}" for i in range(n_nodes)]
    x, y = rng.sample(names, 2)

    observed = {x, y}
    for v in names:
        if v not in (x, y) and rng.random() > 0.2:
            observed.add(v)

    G = nx.DiGraph()
    G.add_nodes_from(names)
    edges = []
    edge_prob = rng.uniform(0.25, 0.55)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_prob:
                G.add_edge(names[i], names[j])
                edges.append((names[i], names[j]))

    other_obs = [v for v in observed if v not in (x, y)]
    k = rng.randint(0, len(other_obs))
    z_list = rng.sample(other_obs, k)
    z_set = set(z_list)

    ds_id = f"rand_{seed}"
    with RelateStore(":memory:") as store:
        def _load(conn):
            run_query(
                conn,
                "UNWIND $vs AS v CREATE (:Variable {uid: v.uid, dataset_id: v.ds, name: v.name, observed: v.obs})",
                {
                    "vs": [
                        {"uid": f"{ds_id}:{v}", "ds": ds_id, "name": v, "obs": v in observed}
                        for v in names
                    ]
                },
            )
            if edges:
                run_query(
                    conn,
                    "UNWIND $es AS e MATCH (a:Variable {uid: e.s}), (b:Variable {uid: e.d}) CREATE (a)-[:CAUSES]->(b)",
                    {"es": [{"s": f"{ds_id}:{s}", "d": f"{ds_id}:{d}"} for s, d in edges]},
                )

        store.run_in_commit_tx(_load)
        engine = CausalEngine(store)

        # Oracle Check 1: Direct d-separation in G
        nx_dsep = nx.is_d_separator(G, {x}, {y}, z_set)
        rel_dsep = engine.check_d_separation(ds_id, x, y, z_list, limit=1).is_d_separated
        assert rel_dsep == nx_dsep, f"d-sep mismatch on seed={seed}: edges={edges}, x={x}, y={y}, z={z_list}"

        # Oracle Check 2: Proper Backdoor adjustment validity
        nx_adj = _nx_proper_backdoor_valid(G, x, y, z_set, observed)
        rel_adj, _, _ = engine.is_valid_adjustment_set(ds_id, x, y, z_list, witness_limit=1)
        assert rel_adj == nx_adj, f"adj mismatch on seed={seed}: edges={edges}, x={x}, y={y}, z={z_list}"

        # Oracle Check 3: Minimal valid set passes NetworkX AND is inclusion-minimal
        minimal, _ = engine.find_minimal_adjustment_set(ds_id, x, y)
        if minimal is not None:
            min_set = set(minimal)
            assert _nx_proper_backdoor_valid(G, x, y, min_set, observed) is True
            for drop_node in minimal:
                assert _nx_proper_backdoor_valid(G, x, y, min_set - {drop_node}, observed) is False