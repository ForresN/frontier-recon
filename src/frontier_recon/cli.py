"""Command-line interface.

    frontier-recon "problem statement" [--depth ...] [--budget ...] ...
    frontier-recon audit <run_dir>      # re-run the citation guard on a stored run
    frontier-recon schema               # print the brief JSON Schema
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .evidence import EvidenceStore
from .guard import check_brief
from .recon import recon
from .schema import Brief, brief_json_schema


def _cmd_recon(args: argparse.Namespace) -> int:
    brief = recon(
        args.problem,
        depth=args.depth,
        recency_window_days=args.recency_days,
        max_sources=args.max_sources,
        budget_usd=args.budget,
        max_wall_seconds=args.max_seconds,
        max_fetches=args.max_fetches,
        strict=args.strict,
        entailment=not args.no_entailment,
        entailment_threshold=args.entailment_threshold,
        out_dir=args.out,
    )
    paths = brief.output_paths
    print(f"\nstatus: {brief.run.status.value}", file=sys.stderr)
    print(f"sources fetched: {brief.evidence_manifest.count}", file=sys.stderr)
    print(f"cost: ${brief.run.cost.usd:.4f} / {brief.run.cost.wall_seconds:.0f}s / "
          f"{brief.run.cost.fetches} fetches", file=sys.stderr)
    print(f"brief:    {paths.get('brief_md')}", file=sys.stderr)
    print(f"sidecar:  {paths.get('brief_json')}", file=sys.stderr)
    print(f"evidence: {paths.get('evidence_dir')}", file=sys.stderr)
    if args.print:
        md = Path(paths["brief_md"]).read_text(encoding="utf-8")
        print("\n" + md)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    brief_path = run_dir / "brief.json"
    if not brief_path.exists():
        print(f"no brief.json in {run_dir}", file=sys.stderr)
        return 2
    brief = Brief.model_validate_json(brief_path.read_text(encoding="utf-8"))
    store = EvidenceStore.load(run_dir)
    md_path = run_dir / "brief.md"
    markdown = md_path.read_text(encoding="utf-8") if md_path.exists() else None
    report = check_brief(brief, store, markdown=markdown, marker_map=brief.render_markers)
    print(report.summary())
    for a in report.advisories:
        print(f"  (advisory) {a}")
    return 0 if report.ok else 1


def _cmd_schema(_args: argparse.Namespace) -> int:
    print(json.dumps(brief_json_schema(), indent=2))
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    from .health import check_all
    results = check_all()
    print("provider connectivity:")
    for r in results:
        print(r.line())
    configured = [r for r in results if r.configured]
    failed = [r for r in configured if not r.ok]
    print(f"\n{len(configured) - len(failed)}/{len(configured)} configured providers OK", file=sys.stderr)
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="frontier-recon",
        description="Grounded research reconnaissance — a cited brief on the cutting edge.",
    )
    p.add_argument("--version", action="version", version=f"frontier-recon {__version__}")
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("recon", help="run reconnaissance (default command)")
    r.add_argument("problem", help="problem / sub-problem / method question (free text)")
    r.add_argument("--depth", choices=["quick", "standard", "deep"], default="standard")
    r.add_argument("--recency-days", type=int, default=365)
    r.add_argument("--max-sources", type=int, default=24)
    r.add_argument("--budget", type=float, default=1.0, help="USD soft cap")
    r.add_argument("--max-seconds", type=int, default=240, help="wall-time hard cap")
    r.add_argument("--max-fetches", type=int, default=40)
    r.add_argument("--strict", action="store_true",
                   help="drop unverifiable claims instead of flagging them")
    r.add_argument("--no-entailment", action="store_true",
                   help="skip the Tier-3 advisory entailment judge (LLM call)")
    r.add_argument("--entailment-threshold", type=float, default=0.5,
                   help="entailment score below this flags a claim weakly-supported")
    r.add_argument("--out", default=None, help="output base dir (default ./runs)")
    r.add_argument("--print", action="store_true", help="print the brief to stdout")
    r.set_defaults(func=_cmd_recon)

    a = sub.add_parser("audit", help="re-run the citation guard on a stored run dir")
    a.add_argument("run_dir")
    a.set_defaults(func=_cmd_audit)

    s = sub.add_parser("schema", help="print the brief JSON Schema")
    s.set_defaults(func=_cmd_schema)

    d = sub.add_parser("doctor", help="probe provider connectivity (uses .env)")
    d.set_defaults(func=_cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    # Allow `frontier-recon "problem"` as shorthand for the recon subcommand.
    if argv and argv[0] not in {"recon", "audit", "schema", "doctor", "-h", "--help", "--version"}:
        argv = ["recon", *argv]
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
