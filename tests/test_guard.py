"""The anti-hallucination guard tests — the CI gate.

`test_golden_passes` proves a real-shaped brief is Tier-1 clean. The adversarial
matrix proves the guard REJECTS each failure mode: if any of these starts passing,
the build fails. This is what makes "fabricate a citation -> build breaks" real.
"""

from __future__ import annotations

import pytest

from frontier_recon.evidence import EvidenceStore
from frontier_recon.guard import check_brief, check_referential_integrity
from frontier_recon.schema import Brief, Citation

from ._factory import build_golden, FETCHED_AT  # noqa: F401


@pytest.fixture()
def golden(tmp_path):
    brief, store, md = build_golden(tmp_path)
    return brief, store, md, tmp_path


# --------------------------------------------------------------------------- #
# Golden must PASS                                                              #
# --------------------------------------------------------------------------- #
def test_golden_passes(golden):
    brief, store, md, _ = golden
    report = check_brief(brief, store, markdown=md, marker_map=brief.render_markers)
    assert report.ok, report.summary()
    assert report.checked_claims >= 2
    assert report.checked_citations >= 2


def test_golden_audit_roundtrip(golden):
    """Reload from disk exactly as `frontier-recon audit` does, then re-check."""
    _, _, _, run_dir = golden
    brief = Brief.model_validate_json((run_dir / "brief.json").read_text(encoding="utf-8"))
    store = EvidenceStore.load(run_dir)
    md = (run_dir / "brief.md").read_text(encoding="utf-8")
    report = check_brief(brief, store, markdown=md, marker_map=brief.render_markers)
    assert report.ok, report.summary()


# --------------------------------------------------------------------------- #
# Adversarial matrix — each MUST fail with its specific code                    #
# --------------------------------------------------------------------------- #
def _codes(report):
    return {v.code for v in report.violations}


def test_fabricated_quote_is_rejected(golden):
    """1.6 — the killer check: a quote not present verbatim in any source."""
    brief, store, _, _ = golden
    brief.methods[0].citations  # sanity
    cit = brief.citation_by_id(brief.methods[0].citations[0])
    cit.quote = "reaches 999 TFLOPs/s with a 50x speedup over everything"  # fabricated number
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.6_quote_not_in_source" in _codes(report)


def test_uncited_claim_is_rejected(golden):
    """1.1 — a claim with no citations and not flagged unverified."""
    brief, store, _, _ = golden
    brief.methods[0].citations = []
    brief.methods[0].unverified = False
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.1_uncited_claim" in _codes(report)


def test_unverified_flag_is_allowed(golden):
    """The escape hatch: an honestly-flagged unverified claim passes 1.1."""
    brief, store, _, _ = golden
    brief.methods[0].citations = []
    brief.methods[0].unverified = True
    report = check_referential_integrity(brief, store)
    assert "1.1_uncited_claim" not in _codes(report)


def test_dangling_citation_id_is_rejected(golden):
    """1.2 — claim references a citation_id that does not exist."""
    brief, store, _, _ = golden
    brief.methods[0].citations = ["cit_does_not_exist"]
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.2_dangling_citation_id" in _codes(report)


def test_phantom_source_is_rejected(golden):
    """1.3 — a citation pointing at a source_id with no evidence record."""
    brief, store, _, _ = golden
    brief.citations.append(Citation(citation_id="cit_phantom", source_id="src_nope",
                                    quote="whatever"))
    brief.methods[0].citations = ["cit_phantom"]
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.3_phantom_source" in _codes(report)


def test_tampered_bytes_are_rejected(golden):
    """1.4 — raw evidence bytes edited after hashing."""
    brief, store, _, run_dir = golden
    # corrupt the raw file on disk, then reload the store
    raw_files = list((run_dir / "evidence" / "raw").glob("*"))
    assert raw_files
    raw_files[0].write_bytes(b"TAMPERED CONTENT THAT DOES NOT MATCH THE HASH")
    reloaded = EvidenceStore.load(run_dir)
    report = check_referential_integrity(brief, reloaded)
    assert not report.ok
    assert "1.4_tampered_or_missing_bytes" in _codes(report)


def test_out_of_window_evidence_is_rejected(golden):
    """1.5 — evidence fetched outside the run window (e.g. recycled from a prior run)."""
    brief, store, _, _ = golden
    rec = store.all()[0]
    rec.fetched_at = "2020-01-01T00:00:00Z"  # long before the run window
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.5_evidence_out_of_window" in _codes(report)


def test_broken_provenance_is_rejected(golden):
    """1.7 — a synthesis claim's rests_on points to a missing claim_id."""
    brief, store, _, _ = golden
    brief.methods[0].rests_on = ["c_missing_parent"]
    report = check_referential_integrity(brief, store)
    assert not report.ok
    assert "1.7_broken_provenance" in _codes(report)


def test_orphan_marker_in_markdown_is_rejected(golden):
    """2.1 — a citation marker in the rendered markdown with no backing citation."""
    brief, store, md, _ = golden
    tampered_md = md + "\n\nSmuggled uncited claim [S99]."
    report = check_brief(brief, store, markdown=tampered_md, marker_map=brief.render_markers)
    assert not report.ok
    assert "2.1_orphan_marker" in _codes(report)
