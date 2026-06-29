"""Tier-2 markdown <-> JSON parity, and enforce() coercion behaviour."""

from __future__ import annotations

from frontier_recon.evidence import EvidenceStore
from frontier_recon.guard import check_markdown_parity, check_referential_integrity, enforce
from frontier_recon.render import render_markdown

from ._factory import build_golden


def test_rendered_markdown_has_no_orphan_markers(tmp_path):
    brief, store, md = build_golden(tmp_path)
    report = check_markdown_parity(md, brief, brief.render_markers)
    assert report.ok, report.summary()
    # every defined marker should actually appear in the render
    for marker in brief.render_markers:
        assert f"[{marker}]" in md


def test_references_section_lists_every_source(tmp_path):
    brief, store, md = build_golden(tmp_path)
    assert "## References" in md
    for rec in store.all():
        assert rec.canonical_url in md
        assert rec.content_sha256[:12] in md  # auditable sha prefix shown


def test_enforce_drops_unverifiable_citation_and_flags_claim(tmp_path):
    brief, store, _ = build_golden(tmp_path)
    # Corrupt a citation's quote so it no longer resolves, then enforce.
    cit = brief.citation_by_id(brief.methods[0].citations[0])
    cit.quote = "a quote that is definitely not in the source text at all"
    notes = enforce(brief, store)
    assert any("unverifiable" in n or "unverified" in n for n in notes)
    # After enforce, the brief must be Tier-1 clean (claim flagged unverified).
    report = check_referential_integrity(brief, store)
    assert report.ok, report.summary()
    assert brief.methods[0].unverified is True


def test_strict_mode_drops_fully_unverified_claims(tmp_path):
    brief, store, _ = build_golden(tmp_path)
    cit = brief.citation_by_id(brief.methods[0].citations[0])
    cit.quote = "nope not present"
    enforce(brief, store, strict=True)
    assert all(m.name != "FlashAttention-3" for m in brief.methods)
