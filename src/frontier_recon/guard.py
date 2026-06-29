"""Citation enforcement — the anti-hallucination guard.

Four tiers. **Tiers 0-2 are the hard CI gate** (deterministic, no network).
Tier 3 (semantic entailment) is advisory: it annotates weakly-supported claims but
never fails the build.

  Tier 0  schema validation                (pydantic / JSON Schema)
  Tier 1  referential integrity & provenance (THE gate — see checks below)
  Tier 2  markdown <-> JSON parity          (no uncited prose smuggled into the render)
  Tier 3  semantic entailment               (advisory LLM judge; separate module)

Tier 1 fails if ANY of:
  1.1  a claim has no citations AND is not flagged ``unverified``
  1.2  a claim references a citation_id that does not resolve
  1.3  a citation's source_id does not resolve to an evidence record
  1.4  an evidence record's raw bytes are missing or re-hash != content_sha256
  1.5  an evidence record's fetched_at falls outside the run window
  1.6  a citation's quote is not a verbatim (normalized) substring of the source
  1.7  an evaluative/speculative claim's rests_on points to a missing claim_id

The same module exposes ``enforce`` which the pipeline runs on freshly-synthesised
briefs to *coerce* them to pass (drop bad citations; flag/drop unsupported claims),
so a produced brief is always Tier-1 clean. CI then guards against regressions and
against the adversarial fixtures that MUST fail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .evidence import EvidenceStore, find_quote_span
from .schema import Brief, Claim


# --------------------------------------------------------------------------- #
# Report types                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class Violation:
    tier: int
    code: str            # e.g. "1.6_quote_not_in_source"
    claim_id: str | None
    citation_id: str | None
    detail: str

    def __str__(self) -> str:
        loc = []
        if self.claim_id:
            loc.append(f"claim={self.claim_id}")
        if self.citation_id:
            loc.append(f"cite={self.citation_id}")
        return f"[T{self.tier} {self.code}] {' '.join(loc)} :: {self.detail}"


@dataclass
class GuardReport:
    violations: list[Violation] = field(default_factory=list)
    advisories: list[str] = field(default_factory=list)
    checked_claims: int = 0
    checked_citations: int = 0

    @property
    def ok(self) -> bool:
        """True iff there are no hard (Tier 0-2) violations."""
        return not any(v.tier <= 2 for v in self.violations)

    def hard_violations(self) -> list[Violation]:
        return [v for v in self.violations if v.tier <= 2]

    def summary(self) -> str:
        if self.ok:
            return (
                f"PASS — {self.checked_claims} claims / {self.checked_citations} citations "
                f"all resolve to fetched evidence."
            )
        lines = [f"FAIL — {len(self.hard_violations())} hard violation(s):"]
        lines += [f"  - {v}" for v in self.hard_violations()]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Helpers                                                                        #
# --------------------------------------------------------------------------- #
def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _claim_needs_citation(claim: Claim) -> bool:
    """Every assertion-bearing claim needs a citation unless explicitly unverified.
    (There are no 'trivial' claim objects — boilerplate prose is not a claim.)"""
    return not claim.unverified


# --------------------------------------------------------------------------- #
# Tier 1 — referential integrity & provenance                                   #
# --------------------------------------------------------------------------- #
def check_referential_integrity(brief: Brief, store: EvidenceStore) -> GuardReport:
    report = GuardReport()
    window_start = _parse_iso(brief.run.started_at)
    window_end = _parse_iso(brief.run.ended_at) or datetime.now(timezone.utc)
    # tolerate small clock skew at the boundaries
    skew = timedelta(seconds=5)

    all_claim_ids = {c.claim_id for c in brief.all_claims()}
    cite_index = {c.citation_id: c for c in brief.citations}

    # Pre-verify every evidence record's bytes once (1.4) and timestamps (1.5).
    bad_bytes: set[str] = set()
    out_of_window: set[str] = set()
    for rec in store.all():
        if not store.verify_record_bytes(rec):
            bad_bytes.add(rec.source_id)
        ft = _parse_iso(rec.fetched_at)
        if ft is None:
            out_of_window.add(rec.source_id)
        elif window_start and not (window_start - skew <= ft <= window_end + skew):
            out_of_window.add(rec.source_id)

    def validate_citation_ref(claim: Claim, cid: str) -> None:
        report.checked_citations += 1
        cit = cite_index.get(cid)
        if cit is None:
            report.violations.append(Violation(
                1, "1.2_dangling_citation_id", claim.claim_id, cid,
                "citation_id referenced by claim does not exist in brief.citations"))
            return
        rec = store.get(cit.source_id)
        if rec is None:
            report.violations.append(Violation(
                1, "1.3_phantom_source", claim.claim_id, cid,
                f"source_id '{cit.source_id}' has no evidence record"))
            return
        if cit.source_id in bad_bytes:
            report.violations.append(Violation(
                1, "1.4_tampered_or_missing_bytes", claim.claim_id, cid,
                f"raw bytes for '{cit.source_id}' missing or sha256 mismatch"))
        if cit.source_id in out_of_window:
            report.violations.append(Violation(
                1, "1.5_evidence_out_of_window", claim.claim_id, cid,
                f"fetched_at '{rec.fetched_at}' outside run window"))
        if find_quote_span(rec.extracted_text, cit.quote) is None:
            report.violations.append(Violation(
                1, "1.6_quote_not_in_source", claim.claim_id, cid,
                f"quote is not a verbatim substring of source '{cit.source_id}': "
                f"{cit.quote[:80]!r}"))

    # Per-claim checks.
    for claim in brief.all_claims():
        report.checked_claims += 1
        if not claim.citations and _claim_needs_citation(claim):
            report.violations.append(Violation(
                1, "1.1_uncited_claim", claim.claim_id, None,
                "claim has no citations and is not flagged unverified"))
        for cid in claim.citations:
            validate_citation_ref(claim, cid)
        for parent in claim.rests_on:
            if parent not in all_claim_ids:
                report.violations.append(Violation(
                    1, "1.7_broken_provenance", claim.claim_id, None,
                    f"rests_on references missing claim_id '{parent}'"))

    # Benchmark leaders carry their own citations — check those too.
    for bench in brief.benchmarks:
        for leader in bench.leaders:
            if not leader.citations and not leader.unverified:
                report.violations.append(Violation(
                    1, "1.1_uncited_claim", bench.claim_id, None,
                    f"benchmark leader '{leader.system}' uncited and not unverified"))
            for cid in leader.citations:
                validate_citation_ref(bench, cid)

    return report


# --------------------------------------------------------------------------- #
# Tier 2 — markdown <-> JSON parity                                             #
# --------------------------------------------------------------------------- #
_MARKER_RE = re.compile(r"\[(S\d+)\]")


def check_markdown_parity(markdown: str, brief: Brief, marker_map: dict[str, str]) -> GuardReport:
    """``marker_map`` maps render markers ([S1], [S2], ...) -> citation_id. Fails on
    any marker in the rendered markdown with no backing citation, and warns if a
    citation never appears as a marker."""
    report = GuardReport()
    used = set(_MARKER_RE.findall(markdown))
    valid_markers = set(marker_map.keys())
    cite_ids = {c.citation_id for c in brief.citations}

    for m in used:
        cid = marker_map.get(m)
        if cid is None:
            report.violations.append(Violation(
                2, "2.1_orphan_marker", None, None,
                f"markdown marker [{m}] has no entry in the citation map"))
        elif cid not in cite_ids:
            report.violations.append(Violation(
                2, "2.2_marker_to_phantom_citation", None, cid,
                f"marker [{m}] maps to citation_id '{cid}' not present in brief"))
    for m in valid_markers - used:
        report.advisories.append(f"citation marker [{m}] defined but never rendered")
    return report


# --------------------------------------------------------------------------- #
# Top-level check (Tiers 0-2) used by CI                                         #
# --------------------------------------------------------------------------- #
def check_brief(
    brief: Brief,
    store: EvidenceStore,
    markdown: str | None = None,
    marker_map: dict[str, str] | None = None,
) -> GuardReport:
    report = check_referential_integrity(brief, store)
    if markdown is not None and marker_map is not None:
        p2 = check_markdown_parity(markdown, brief, marker_map)
        report.violations.extend(p2.violations)
        report.advisories.extend(p2.advisories)
    return report


# --------------------------------------------------------------------------- #
# enforce — coerce a freshly-synthesised brief to be Tier-1 clean                #
# --------------------------------------------------------------------------- #
def enforce(brief: Brief, store: EvidenceStore, strict: bool = False) -> list[str]:
    """Drop citations whose quote does not resolve; flag (or, in strict mode, blank)
    claims left with no support. Returns human-readable notes about what changed.

    After this runs, ``check_referential_integrity`` should return ``ok``. Called by
    the pipeline so produced briefs always pass the gate; the CI test exists to catch
    regressions in this function and to prove the guard rejects adversarial inputs.
    """
    notes: list[str] = []
    cite_index = {c.citation_id: c for c in brief.citations}
    kept_citation_ids: set[str] = set()

    def valid_citation(cid: str) -> bool:
        cit = cite_index.get(cid)
        if cit is None:
            return False
        rec = store.get(cit.source_id)
        if rec is None or not store.verify_record_bytes(rec):
            return False
        return find_quote_span(rec.extracted_text, cit.quote) is not None

    def fix_claim(claim: Claim, label: str) -> None:
        good = [cid for cid in claim.citations if valid_citation(cid)]
        dropped = set(claim.citations) - set(good)
        if dropped:
            notes.append(f"{label} {claim.claim_id}: dropped {len(dropped)} unverifiable citation(s)")
        claim.citations = good
        kept_citation_ids.update(good)
        if not good:
            claim.unverified = True
            claim.confidence = claim.confidence.__class__.low
            notes.append(f"{label} {claim.claim_id}: no verifiable citation -> marked unverified")

    for c in brief.framing_claims:
        fix_claim(c, "framing")
    for c in brief.methods:
        fix_claim(c, "method")
    for c in brief.repos:
        fix_claim(c, "repo")
    for c in brief.benchmarks:
        fix_claim(c, "benchmark")
        for leader in c.leaders:
            good = [cid for cid in leader.citations if valid_citation(cid)]
            if set(leader.citations) - set(good):
                notes.append(f"benchmark leader {leader.system}: dropped unverifiable citation(s)")
            leader.citations = good
            kept_citation_ids.update(good)
            if not good:
                leader.unverified = True
    for c in brief.synthesis.combine:
        fix_claim(c, "synthesis.combine")
    if brief.synthesis.novel_angle:
        fix_claim(brief.synthesis.novel_angle, "synthesis.novel_angle")
    for c in brief.synthesis.gaps:
        fix_claim(c, "synthesis.gap")

    # Optionally prune now-orphaned citations from the brief's citation list.
    if strict:
        before = len(brief.citations)
        brief.citations = [c for c in brief.citations if c.citation_id in kept_citation_ids]
        if len(brief.citations) != before:
            notes.append(f"strict: pruned {before - len(brief.citations)} orphan citation(s)")
        # In strict mode, drop fully-unverified claims rather than keeping them flagged.
        brief.methods = [m for m in brief.methods if not m.unverified]
        brief.repos = [r for r in brief.repos if not r.unverified]
        brief.synthesis.combine = [s for s in brief.synthesis.combine if not s.unverified]
        brief.synthesis.gaps = [s for s in brief.synthesis.gaps if not s.unverified]

    return notes
