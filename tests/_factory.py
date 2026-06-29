"""Offline fixture factory — builds a real run dir (brief.json + evidence store)
WITHOUT any network, so the guard tests are fully hermetic.

The golden fixture is constructed exactly the way the pipeline constructs briefs
(EvidenceStore.add -> _CitationFactory -> enforce), so a passing golden proves the
real path produces Tier-1-clean briefs; the adversarial mutators then prove the guard
rejects each failure mode.
"""

from __future__ import annotations

from pathlib import Path

from frontier_recon.evidence import EvidenceStore
from frontier_recon.guard import enforce
from frontier_recon.render import render_markdown
from frontier_recon.schema import (
    Brief,
    EvidenceManifest,
    Knobs,
    MethodClaim,
    Problem,
    Recency,
    RepoClaim,
    RunInfo,
    RunStatus,
    SourceType,
)
from frontier_recon.synthesize import _CitationFactory

RUN_ID = "run_20260629T120000Z_abc123"
WINDOW_START = "2026-06-29T12:00:00Z"
FETCHED_AT = "2026-06-29T12:01:00Z"
WINDOW_END = "2026-06-29T12:05:00Z"

PAPER_TEXT = (
    "FlashAttention-3: Fast and Accurate Attention with Asynchrony\n\n"
    "We present FlashAttention-3, an exact attention algorithm that reorders the "
    "computation to minimize reads and writes to GPU high-bandwidth memory. On H100 "
    "GPUs it reaches up to 740 TFLOPs/s, a 1.5-2.0x speedup over FlashAttention-2."
)
REPO_TEXT = (
    "Repository: Dao-AILab/flash-attention\n"
    "Description: Fast and memory-efficient exact attention\n"
    "Stars: 12345\n"
    "License: BSD-3-Clause\n"
    "Last pushed: 2026-05-20T00:00:00Z\n"
    "URL: https://github.com/Dao-AILab/flash-attention\n"
)


def build_golden(run_dir: str | Path) -> tuple[Brief, EvidenceStore, str]:
    run_dir = Path(run_dir)
    store = EvidenceStore(run_dir, RUN_ID)

    e_paper = store.add(
        url="https://arxiv.org/abs/2407.08608",
        raw_bytes=PAPER_TEXT.encode("utf-8"),
        extracted_text=PAPER_TEXT,
        source_type=SourceType.arxiv,
        fetch_method="arxiv_api",
        fetched_at=FETCHED_AT,
        title="FlashAttention-3",
        published_at="2024-07-11",
        ext=".txt",
    )
    e_repo = store.add(
        url="https://github.com/Dao-AILab/flash-attention",
        raw_bytes=REPO_TEXT.encode("utf-8"),
        extracted_text=REPO_TEXT,
        source_type=SourceType.github,
        fetch_method="github_api",
        fetched_at=FETCHED_AT,
        title="Dao-AILab/flash-attention",
        published_at="2026-05-20T00:00:00Z",
        ext=".json",
    )

    cf = _CitationFactory(store)
    m_quote = ("an exact attention algorithm that reorders the computation to minimize "
               "reads and writes to GPU high-bandwidth memory")
    m_cite = cf.cite(e_paper.source_id, m_quote, locator="abstract")
    r_desc = cf.cite(e_repo.source_id, "Description: Fast and memory-efficient exact attention")
    r_stars = cf.cite(e_repo.source_id, "Stars: 12345")
    r_lic = cf.cite(e_repo.source_id, "License: BSD-3-Clause")

    method = MethodClaim(
        claim_id="c_m01", name="FlashAttention-3",
        what_it_does=m_quote,
        tradeoffs="Hardware-specific (tuned for H100); exact, not approximate.",
        citations=[m_cite], text="FlashAttention-3 exact attention",
    )
    repo = RepoClaim(
        claim_id="c_r01", name="Dao-AILab/flash-attention",
        does_well="Fast and memory-efficient exact attention",
        maturity="Stars: 12345; Last pushed 2026-05-20",
        license="BSD-3-Clause",
        citations=[c for c in [r_desc, r_stars, r_lic] if c],
        text="flash-attention repo",
    )

    run = RunInfo(
        run_id=RUN_ID, tool_version="0.1.0",
        started_at=WINDOW_START, ended_at=WINDOW_END,
        knobs=Knobs(), status=RunStatus.complete,
    )
    brief = Brief(
        brief_id="brief_golden", run=run,
        problem=Problem(raw="efficient exact attention for long context",
                        subqueries=["efficient exact attention"]),
        framing="Reconnaissance for efficient exact attention.",
        methods=[method], repos=[repo],
        citations=cf.citations, render_markers=cf.marker_map,
        recency=Recency(newest_source="2026-05-20T00:00:00Z", oldest_source="2024-07-11"),
        evidence_manifest=EvidenceManifest(
            count=len(store.all()),
            source_ids=[r.source_id for r in store.all()],
            merkle_root=store.merkle_root(),
        ),
    )
    enforce(brief, store)
    # persist like a real run
    md = render_markdown(brief, store, brief.render_markers)
    (run_dir / "brief.md").write_text(md, encoding="utf-8")
    (run_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    return brief, store, md
