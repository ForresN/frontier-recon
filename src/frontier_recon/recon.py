"""Top-level orchestration: ``recon(problem, **knobs) -> Brief``.

This is the loop's "investigate" phase. It is sandboxed: its only side effects are
writing the brief (markdown + JSON sidecar) and the evidence store under a run dir.
It degrades gracefully — a budget/time cap or a missing key yields a partial or
degraded brief that says so, never an overrun and never a fabrication.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .budget import BudgetTracker
from .config import Settings
from .entailment import judge_brief
from .evidence import EvidenceStore
from .guard import check_brief, enforce
from .render import render_markdown
from .retrieve import Retriever
from .schema import (
    Brief,
    EvidenceManifest,
    Knobs,
    Problem,
    ProviderInfo,
    Recency,
    RunInfo,
    RunStatus,
)
from .synthesize import Synthesizer

_WORD = re.compile(r"[a-z0-9]+")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _make_run_id(problem: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h = hashlib.sha256(problem.encode("utf-8")).hexdigest()[:6]
    return f"run_{stamp}_{h}"


def _subqueries(problem: str) -> list[str]:
    """Cheap query expansion to widen coverage without an LLM call. Survey the field,
    don't tunnel on one phrasing."""
    base = problem.strip()
    core = " ".join(w for w in _WORD.findall(base.lower()) if len(w) > 2)[:120] or base
    expansions = [
        base,
        f"{core} state of the art",
        f"{core} benchmark leaderboard",
        f"{core} github implementation",
        f"{core} survey 2025 2026",
    ]
    # dedupe, preserve order
    seen, out = set(), []
    for q in expansions:
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def recon(
    problem: str,
    *,
    depth: str = "standard",
    recency_window_days: int = 365,
    max_sources: int = 24,
    budget_usd: float = 1.0,
    max_wall_seconds: int = 240,
    max_fetches: int = 40,
    strict: bool = False,
    entailment: bool = True,
    entailment_threshold: float = 0.5,
    out_dir: str | Path | None = None,
    settings: Settings | None = None,
    clock=None,
) -> Brief:
    """Produce a cited brief on the cutting edge of ``problem``.

    Returns a :class:`Brief`. Writes ``brief.md``, ``brief.json`` and an evidence
    store under ``out_dir/<run_id>/`` (default: ``./runs``).
    """
    settings = settings or Settings.load()
    # depth presets adjust source breadth
    if depth == "quick":
        max_sources = min(max_sources, 8)
    elif depth == "deep":
        max_sources = max(max_sources, 32)

    knobs = Knobs(
        depth=depth, recency_window_days=recency_window_days, max_sources=max_sources,
        budget_usd=budget_usd, max_wall_seconds=max_wall_seconds,
        max_fetches=max_fetches, strict=strict,
        entailment=entailment, entailment_threshold=entailment_threshold,
    )

    run_id = _make_run_id(problem)
    base = Path(out_dir) if out_dir else Path.cwd() / "runs"
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    budget = BudgetTracker(
        max_usd=budget_usd, max_wall_seconds=max_wall_seconds,
        max_fetches=max_fetches, clock=clock or BudgetTracker.clock,
    )

    problem_obj = Problem(
        raw=problem,
        normalized=" ".join(_WORD.findall(problem.lower())),
        subqueries=_subqueries(problem),
    )
    run = RunInfo(
        run_id=run_id, tool_version=config.__version__, started_at=_now_iso(),
        knobs=knobs, status=RunStatus.complete,
    )

    store = EvidenceStore(run_dir, run_id)

    # --- retrieve ---------------------------------------------------------- #
    retriever = Retriever(settings, knobs, budget)
    rr = retriever.retrieve(problem_obj.subqueries, store)
    run.degradation_notes.extend(rr.notes)

    # --- synthesise -------------------------------------------------------- #
    synth = Synthesizer(settings, budget)
    brief_id = "brief_" + run_id[4:]
    brief, mode = synth.synthesize(problem_obj, rr.records, store, run, brief_id)

    # --- enforce the citation guard (coerce brief to be Tier-1 clean) ------ #
    enforce_notes = enforce(brief, store, strict=strict)
    run.degradation_notes.extend(enforce_notes)

    # --- Tier-3 advisory: semantic entailment (never fails the build) ------ #
    if knobs.entailment and synth.llm.available() and budget.can_synthesize():
        ent = judge_brief(brief, synth.llm, threshold=knobs.entailment_threshold,
                          model_name=settings.anthropic_model)
        budget.note_llm(ent.tokens)
        note = ent.summary()
        if ent.advisories:
            note += "\n  " + "\n  ".join(ent.advisories)
        brief.confidence_notes = (brief.confidence_notes + "\n\n[Tier-3 advisory] " + note).strip()

    # --- finalise run metadata --------------------------------------------- #
    run.ended_at = _now_iso()
    run.cost = budget.report()
    run.providers = _provider_info(settings, rr.providers_used, mode)
    run.status = _status(mode, brief, rr, budget)

    # recency
    dates = [r.published_at for r in store.all() if r.published_at]
    fetched = [r.fetched_at for r in store.all()]
    brief.recency = Recency(
        newest_source=max(dates) if dates else (max(fetched) if fetched else None),
        oldest_source=min(dates) if dates else None,
    )
    brief.evidence_manifest = EvidenceManifest(
        count=len(store.all()),
        source_ids=[r.source_id for r in store.all()],
        evidence_dir="evidence",
        merkle_root=store.merkle_root(),
    )

    # --- render + verify ---------------------------------------------------- #
    markdown = render_markdown(brief, store, brief.render_markers)
    report = check_brief(brief, store, markdown=markdown, marker_map=brief.render_markers)
    if not report.ok:
        # Should not happen after enforce(); record it loudly rather than hide it.
        run.degradation_notes.append(
            "INTERNAL: guard found residual violations after enforce — see brief.json")
        brief.confidence_notes += (
            "\n\n[guard] residual violations:\n" + report.summary())

    # --- write outputs (the only side effects) ----------------------------- #
    md_path = run_dir / "brief.md"
    json_path = run_dir / "brief.json"
    md_path.write_text(markdown, encoding="utf-8")
    brief.output_paths = {
        "run_dir": str(run_dir),
        "brief_md": str(md_path),
        "brief_json": str(json_path),
        "evidence_dir": str(run_dir / "evidence"),
    }
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    return brief


def _provider_info(settings: Settings, used: list[str], mode: str) -> list[ProviderInfo]:
    infos = [ProviderInfo(name=n, role="search" if n != "web" else "fetch") for n in used]
    if mode == "llm":
        infos.append(ProviderInfo(name="anthropic", role="synthesis",
                                  model=settings.anthropic_model))
    else:
        infos.append(ProviderInfo(name="extractive", role="synthesis"))
    return infos


def _status(mode: str, brief: Brief, rr, budget: BudgetTracker) -> RunStatus:
    if not brief.all_claims():
        return RunStatus.failed
    if budget.exhausted() or any("partial" in n or "cap reached" in n
                                 for n in rr.notes):
        return RunStatus.partial
    if mode == "extractive":
        return RunStatus.degraded
    return RunStatus.complete
