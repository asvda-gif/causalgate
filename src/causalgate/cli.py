"""Offline CLI for testing CausalGate directly against data/causalgate.rl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .db import RelateStore
from .engine import CausalEngine
from .interceptor import audit_analysis_code
from .stats import run_falsification_for_dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "causalgate.rl"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="causalgate",
        description="CausalGate: Embedded Relate Causal-Inference Firewall CLI",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to .rl database file")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_disc = sub.add_parser("discover", help="Search causal graphs via Relate native SEARCH")
    p_disc.add_argument("query", help="Search query text")

    p_audit = sub.add_parser("audit", help="Audit Python or SQL snippet against a causal DAG")
    p_audit.add_argument("--dataset", required=True)
    p_audit.add_argument("--lang", default="auto", choices=["auto", "python", "sql"])
    p_audit.add_argument("--code", required=True)

    p_stress = sub.add_parser("stress", help="Run ACID rollback confounder & edge-flip stress test")
    p_stress.add_argument("--dataset", required=True)
    p_stress.add_argument("--treatment", required=True)
    p_stress.add_argument("--outcome", required=True)
    p_stress.add_argument("--controls", nargs="*", default=[])

    p_blast = sub.add_parser("blast-radius", help="Preview transactional :AuditRecord Blast Radius")
    p_blast.add_argument("--dataset", required=True)
    p_blast.add_argument("--add-edge", nargs=2, action="append", default=[], metavar=("SRC", "DST"))
    p_blast.add_argument("--remove-edge", nargs=2, action="append", default=[], metavar=("SRC", "DST"))

    p_fals = sub.add_parser("falsify", help="Test DAG implied independencies against a CSV file")
    p_fals.add_argument("--dataset", required=True)
    p_fals.add_argument("--csv", required=True)

    args = parser.parse_args()

    with RelateStore(args.db) as store:
        engine = CausalEngine(store)

        if args.cmd == "discover":
            out = engine.discover_causal_context(args.query)
        elif args.cmd == "audit":
            out = audit_analysis_code(engine, args.code, args.dataset, language=args.lang)
        elif args.cmd == "stress":
            out = engine.stress_test_dag(args.dataset, args.treatment, args.outcome, args.controls)
        elif args.cmd == "blast-radius":
            out = engine.stage_dag_revision(
                args.dataset,
                add_edges=[(a, b) for a, b in args.add_edge],
                remove_edges=[(a, b) for a, b in args.remove_edge],
                commit=False,
            )
        elif args.cmd == "falsify":
            out = run_falsification_for_dataset(engine, args.dataset, args.csv)
        else:
            out = {}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()