"""Tier-0 schema checks and evidence-store invariants."""

from __future__ import annotations

from frontier_recon.evidence import EvidenceStore, find_quote_span, canonicalize_url
from frontier_recon.schema import Brief, SourceType, brief_json_schema, normalize

from ._factory import build_golden, PAPER_TEXT


def test_brief_json_schema_exports():
    schema = brief_json_schema()
    assert schema["title"] == "Brief"
    assert "methods" in schema["properties"]
    assert "citations" in schema["properties"]


def test_brief_roundtrips(tmp_path):
    brief, _, _ = build_golden(tmp_path)
    dumped = brief.model_dump_json()
    again = Brief.model_validate_json(dumped)
    assert again.brief_id == brief.brief_id
    assert len(again.methods) == len(brief.methods)
    assert again.citations[0].quote == brief.citations[0].quote


def test_canonicalize_url_strips_tracking_and_fragments():
    a = canonicalize_url("https://Example.com/Path/?utm_source=x&q=1#frag")
    assert a == "https://example.com/Path?q=1"


def test_quote_span_matches_despite_whitespace():
    text = "Hello   world\n\nthis is\tFlashAttention-3 here."
    span = find_quote_span(text, "flashattention-3")
    assert span is not None
    s, e = span
    assert "flashattention-3" in normalize(text[s:e])


def test_quote_span_rejects_absent_quote():
    assert find_quote_span(PAPER_TEXT, "this phrase is simply not present anywhere") is None


def test_evidence_bytes_verify(tmp_path):
    _, store, _ = build_golden(tmp_path)
    for rec in store.all():
        assert store.verify_record_bytes(rec)


def test_evidence_dedup_same_url_and_content(tmp_path):
    store = EvidenceStore(tmp_path, "run_test")
    a = store.add(url="https://x.com/a", raw_bytes=b"same", extracted_text="same",
                  source_type=SourceType.web, fetch_method="web_fetch",
                  fetched_at="2026-06-29T12:00:00Z")
    b = store.add(url="https://x.com/a", raw_bytes=b"same", extracted_text="same",
                  source_type=SourceType.web, fetch_method="web_fetch",
                  fetched_at="2026-06-29T12:00:00Z")
    assert a.source_id == b.source_id
    assert len(store.all()) == 1
