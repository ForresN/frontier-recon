"""Render a Brief to markdown.

The markdown is a *view* of the structured brief. Every assertion appears with its
[S#] citation marker; the surrounding prose is fixed template carrying no assertions.
The marker -> citation_id map is returned so the Tier-2 parity guard can confirm the
render did not smuggle in any uncited marker.
"""

from __future__ import annotations

from .evidence import EvidenceStore
from .schema import Brief, Claim, RunStatus


def _reverse_markers(marker_map: dict[str, str]) -> dict[str, str]:
    """citation_id -> marker ([S#])."""
    return {cid: marker for marker, cid in marker_map.items()}


def _markers_for(claim: Claim, rev: dict[str, str]) -> str:
    ms = [f"[{rev[c]}]" for c in claim.citations if c in rev]
    return "".join(ms)


def _ent_tag(claim: Claim) -> str:
    """Inline Tier-3 advisory flag for weakly-supported claims."""
    e = claim.entailment
    if e and e.weak:
        return f" ⚠ _weak support ({e.score:.2f})_"
    return ""


def render_markdown(brief: Brief, store: EvidenceStore, marker_map: dict[str, str]) -> str:
    rev = _reverse_markers(marker_map)
    r = brief.run
    lines: list[str] = []
    status = r.status.value.upper() if isinstance(r.status, RunStatus) else str(r.status).upper()

    lines.append(f"# Frontier Recon — {brief.problem.raw}")
    lines.append("")
    lines.append(
        f"*Generated {r.started_at} · recency window {r.knobs.recency_window_days}d · "
        f"status: **{status}** · sources: {brief.evidence_manifest.count} · "
        f"cost: ${r.cost.usd:.4f} / {r.cost.wall_seconds:.0f}s*"
    )
    lines.append("")
    lines.append(f"> ⚠ **Staleness:** {brief.recency.staleness_warning}")
    if r.degradation_notes:
        lines.append(">")
        lines.append(f"> **Degradation:** {'; '.join(r.degradation_notes)}")
    lines.append("")
    lines.append("> This is a research **aid**, not an oracle. Every claim below is a verbatim")
    lines.append("> fragment of a fetched source (see References); read the sources before relying on them.")
    lines.append("")

    # 1. Problem framing
    lines.append("## 1. Problem framing")
    lines.append("")
    lines.append(brief.framing or brief.problem.raw)
    lines.append("")
    if brief.problem.subqueries:
        lines.append("**Sub-queries investigated:** " + "; ".join(brief.problem.subqueries))
        lines.append("")

    # 2. SOTA methods
    lines.append("## 2. SOTA methods")
    lines.append("")
    if not brief.methods:
        lines.append("_No methods could be grounded in fetched sources._")
        lines.append("")
    for m in brief.methods:
        tag = " _(unverified)_" if m.unverified else ""
        lines.append(f"### {m.name} {_markers_for(m, rev)}{tag}{_ent_tag(m)}")
        if m.what_it_does:
            lines.append(f"- **Does:** {m.what_it_does}")
        if m.tradeoffs:
            lines.append(f"- **Trade-offs:** {m.tradeoffs}")
        lines.append(f"- _confidence: {m.confidence.value}_")
        lines.append("")

    # 3. Repos
    lines.append("## 3. Relevant repos")
    lines.append("")
    if brief.repos:
        lines.append("| Repo | Does well | Maturity | License | Cite |")
        lines.append("| --- | --- | --- | --- | --- |")
        for rp in brief.repos:
            tag = " (unverified)" if rp.unverified else ""
            lines.append(
                f"| {rp.name}{tag} | {_md_cell(rp.does_well)} | {_md_cell(rp.maturity)} | "
                f"{_md_cell(rp.license)} | {_markers_for(rp, rev)} |"
            )
        lines.append("")
    else:
        lines.append("_No repos could be grounded in fetched sources._")
        lines.append("")

    # 4. Benchmarks
    lines.append("## 4. Benchmarks & standings")
    lines.append("")
    if brief.benchmarks:
        for b in brief.benchmarks:
            lines.append(f"### {b.name} {_markers_for(b, rev)}")
            if b.leaders:
                lines.append("| System | Score | As of | Cite |")
                lines.append("| --- | --- | --- | --- |")
                for ld in b.leaders:
                    lc = "".join(f"[{rev[c]}]" for c in ld.citations if c in rev)
                    lines.append(f"| {ld.system} | {ld.score} | {ld.as_of or '—'} | {lc} |")
            else:
                lines.append("_Standings not extracted; benchmark identified only._")
            lines.append("")
    else:
        lines.append("_No benchmark standings could be grounded in fetched sources._")
        lines.append("")

    # 5. Synthesis
    lines.append("## 5. Synthesis — combine / novel angle / gaps")
    lines.append("")
    s = brief.synthesis
    if s.combine:
        lines.append("**Techniques to combine:**")
        for c in s.combine:
            lines.append(f"- {c.text} {_markers_for(c, rev)}{_ent_tag(c)}")
        lines.append("")
    if s.novel_angle and s.novel_angle.text:
        lines.append(f"**Candidate novel angle:** {s.novel_angle.text} "
                     f"{_markers_for(s.novel_angle, rev)}{_ent_tag(s.novel_angle)}")
        lines.append("")
    if s.gaps:
        lines.append("**Gaps & opportunities:**")
        for g in s.gaps:
            lines.append(f"- {g.text} {_markers_for(g, rev)}{_ent_tag(g)}")
        lines.append("")
    if not (s.combine or (s.novel_angle and s.novel_angle.text) or s.gaps):
        lines.append("_No grounded synthesis available._")
        lines.append("")

    # 6. Recency & confidence
    lines.append("## 6. Recency & confidence")
    lines.append("")
    lines.append(f"- Newest source: {brief.recency.newest_source or 'unknown'}")
    lines.append(f"- Oldest source: {brief.recency.oldest_source or 'unknown'}")
    if brief.confidence_notes:
        lines.append(f"- {brief.confidence_notes}")
    lines.append("")

    # 7. What I could not verify
    lines.append("## 7. What I could NOT verify")
    lines.append("")
    if brief.could_not_verify:
        for u in brief.could_not_verify:
            lines.append(f"- **{u.topic}** — {u.reason}")
    else:
        lines.append("_Nothing flagged._")
    lines.append("")

    # References
    lines.append("## References")
    lines.append("")
    lines.append("_Every marker resolves to a source fetched in this run and stored in the "
                 "evidence store (URL + sha256 + timestamp)._")
    lines.append("")
    for marker in sorted(marker_map, key=lambda m: int(m[1:])):
        cid = marker_map[marker]
        cit = brief.citation_by_id(cid)
        if not cit:
            continue
        rec = store.get(cit.source_id)
        if not rec:
            lines.append(f"- **[{marker}]** _(missing evidence record {cit.source_id})_")
            continue
        lines.append(
            f"- **[{marker}]** {rec.title or rec.canonical_url} · {rec.canonical_url} · "
            f"fetched {rec.fetched_at} · sha256 `{rec.content_sha256[:12]}` · "
            f"{rec.source_type.value}"
        )
    lines.append("")
    return "\n".join(lines)


def _md_cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip() or "—"
