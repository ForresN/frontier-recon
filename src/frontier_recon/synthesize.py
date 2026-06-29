"""Synthesis: fetched evidence -> structured, cited claims.

Two modes:
  * LLM (Anthropic): rich synthesis across sources. The prompt forbids invention and
    requires every quote to be copied verbatim from a provided source. The guard then
    drops any quote that is not actually a substring, so hallucinated quotes die.
  * extractive (keyless): a grounded-but-shallow brief built mechanically from source
    metadata/abstracts, where the cited quote IS the text the claim is derived from —
    so it is verbatim by construction. Lower insight, zero hallucination surface.

Synthesis never decides what is true; it arranges what was fetched. The guard decides
what survives.
"""

from __future__ import annotations

import re

from .budget import BudgetTracker
from .config import Settings
from .evidence import EvidenceStore
from .schema import (
    BenchmarkClaim,
    BenchmarkLeader,
    Brief,
    Citation,
    Claim,
    ClaimType,
    Confidence,
    MethodClaim,
    Problem,
    RepoClaim,
    RunInfo,
    SourceType,
    Synthesis,
    SynthesisClaim,
    Unverifiable,
    normalize,
)
from .schema import EvidenceRecord
from .providers.anthropic_llm import AnthropicSynthesizer

_SENT = re.compile(r"(?<=[.!?])\s+")


def first_sentences(text: str, n: int = 2, cap: int = 360) -> str:
    text = text.strip()
    if not text:
        return ""
    parts = _SENT.split(text)
    out = " ".join(parts[:n]).strip()
    return out[:cap].strip()


class _CitationFactory:
    """Mints citations, validating quotes against the store as it goes so only
    verbatim-substring citations ever enter the brief."""

    def __init__(self, store: EvidenceStore):
        self.store = store
        self._n = 0
        self.citations: list[Citation] = []
        self.marker_map: dict[str, str] = {}  # [S#] -> citation_id

    def cite(self, source_id: str, quote: str, locator: str | None = None) -> str | None:
        snip = self.store.make_snippet(source_id, quote)
        if snip is None:
            return None
        self._n += 1
        cid = f"cit_{self._n:03d}"
        marker = f"S{self._n}"
        self.citations.append(Citation(
            citation_id=cid, source_id=source_id, snippet_id=snip.snippet_id,
            quote=snip.text, locator=locator,
        ))
        self.marker_map[marker] = cid
        return cid


class Synthesizer:
    def __init__(self, settings: Settings, budget: BudgetTracker):
        self.settings = settings
        self.budget = budget
        self.llm = AnthropicSynthesizer(
            settings.keys.anthropic, settings.anthropic_model,
            user_agent=settings.user_agent,
        )

    def mode(self) -> str:
        return "llm" if (self.llm.available() and self.budget.can_synthesize()) else "extractive"

    # ----------------------------------------------------------------------- #
    def synthesize(self, problem: Problem, records: list[EvidenceRecord],
                   store: EvidenceStore, run: RunInfo, brief_id: str) -> tuple[Brief, str]:
        cf = _CitationFactory(store)
        if self.mode() == "llm":
            try:
                brief = self._synthesize_llm(problem, records, store, cf, run, brief_id)
                return brief, "llm"
            except Exception as e:  # any LLM/parse failure -> fall back, never fabricate
                run.degradation_notes.append(
                    f"LLM synthesis failed ({type(e).__name__}); fell back to extractive")
        brief = self._synthesize_extractive(problem, records, cf, run, brief_id)
        return brief, "extractive"

    # ----------------------------------------------------------------------- #
    # Extractive (keyless) mode                                                 #
    # ----------------------------------------------------------------------- #
    def _synthesize_extractive(self, problem, records, cf, run, brief_id) -> Brief:
        papers = [r for r in records if r.source_type in
                  (SourceType.arxiv, SourceType.paperswithcode, SourceType.provider_card,
                   SourceType.web)]
        repos = [r for r in records if r.source_type == SourceType.github]
        benches = [r for r in records if r.source_type == SourceType.paperswithcode]

        methods: list[MethodClaim] = []
        cid_n = 0
        for r in papers[:8]:
            desc = first_sentences(r.extracted_text, 2)
            if not desc:
                continue
            cite_id = cf.cite(r.source_id, desc, locator="abstract")
            cid_n += 1
            methods.append(MethodClaim(
                claim_id=f"c_m{cid_n:02d}", name=r.title or r.canonical_url,
                what_it_does=desc,
                tradeoffs="(trade-offs not extracted in keyless mode)",
                claim_type=ClaimType.factual, confidence=Confidence.medium,
                citations=[cite_id] if cite_id else [], unverified=cite_id is None,
                text=f"{r.title}: {desc}",
            ))

        repo_claims: list[RepoClaim] = []
        for i, r in enumerate(repos[:8], 1):
            lines = {ln.split(":", 1)[0]: ln for ln in r.extracted_text.splitlines() if ":" in ln}
            desc_line = lines.get("Description", "")
            stars_line = lines.get("Stars", "")
            lic_line = lines.get("License", "")
            pushed_line = lines.get("Last pushed", "")
            cites = []
            for q in (desc_line, stars_line, pushed_line):
                if q.strip():
                    c = cf.cite(r.source_id, q)
                    if c:
                        cites.append(c)
            license_val = lic_line.split(":", 1)[1].strip() if ":" in lic_line else ""
            repo_claims.append(RepoClaim(
                claim_id=f"c_r{i:02d}", name=r.title or r.canonical_url,
                does_well=desc_line.split(":", 1)[1].strip() if ":" in desc_line else "",
                maturity=f"{stars_line}; {pushed_line}".strip("; "),
                license=license_val,
                claim_type=ClaimType.factual, confidence=Confidence.medium,
                citations=cites, unverified=not cites,
                text=f"{r.title} — {desc_line}",
            ))

        bench_claims: list[BenchmarkClaim] = []
        for i, r in enumerate(benches[:5], 1):
            snip = first_sentences(r.extracted_text, 1)
            c = cf.cite(r.source_id, snip) if snip else None
            bench_claims.append(BenchmarkClaim(
                claim_id=f"c_b{i:02d}", name=r.title or "benchmark",
                leaders=[], claim_type=ClaimType.factual, confidence=Confidence.low,
                citations=[c] if c else [], unverified=c is None,
                text=f"Benchmark-related work: {r.title}",
            ))

        # Minimal, honest synthesis: link the top method and top repo if both exist.
        synth = Synthesis()
        if methods and repo_claims:
            top_m, top_r = methods[0], repo_claims[0]
            synth.combine = [SynthesisClaim(
                claim_id="c_s01",
                text=(f"As a non-NIH starting point, combine the approach in "
                      f"'{top_m.name}' with the implementation in '{top_r.name}' "
                      f"rather than rebuilding from scratch."),
                claim_type=ClaimType.evaluative, confidence=Confidence.low,
                citations=list(dict.fromkeys(top_m.citations + top_r.citations)),
                rests_on=[top_m.claim_id, top_r.claim_id],
            )]
        could_not_verify = [Unverifiable(
            topic="current benchmark standings / SOTA leaders",
            reason=("keyless extractive mode does not parse live leaderboards; "
                    "run with an LLM + search keys for current standings"),
        )]

        brief = Brief(
            brief_id=brief_id, run=run, problem=problem,
            framing=(f"Reconnaissance for: {problem.raw}\n\n"
                     "Generated in keyless extractive mode — claims are drawn "
                     "verbatim from fetched sources; depth is limited."),
            methods=methods, repos=repo_claims, benchmarks=bench_claims,
            synthesis=synth, citations=cf.citations,
            confidence_notes=("Extractive mode: every claim is a verbatim fragment of a "
                              "fetched source. No cross-source reasoning was performed."),
            could_not_verify=could_not_verify,
        )
        brief.render_markers = cf.marker_map
        return brief

    # ----------------------------------------------------------------------- #
    # LLM mode                                                                  #
    # ----------------------------------------------------------------------- #
    def _synthesize_llm(self, problem, records, store, cf, run, brief_id) -> Brief:
        sources_block = self._render_sources(records)
        system = _LLM_SYSTEM
        user = _LLM_USER_TEMPLATE.format(problem=problem.raw, sources=sources_block)
        data, tokens = self.llm.complete_json(system, user, max_tokens=8000)
        self.budget.note_llm(tokens)

        def mk_cites(evidence: list) -> list[str]:
            out = []
            for ev in evidence or []:
                sid = (ev or {}).get("source_id")
                quote = (ev or {}).get("quote", "")
                if not sid or not quote:
                    continue
                c = cf.cite(sid, quote, locator=(ev or {}).get("locator"))
                if c:
                    out.append(c)
            return out

        methods: list[MethodClaim] = []
        for i, m in enumerate(data.get("methods", []) or [], 1):
            cites = mk_cites(m.get("evidence"))
            methods.append(MethodClaim(
                claim_id=f"c_m{i:02d}", name=m.get("name", f"method {i}"),
                what_it_does=m.get("what_it_does", ""),
                tradeoffs=m.get("tradeoffs", ""),
                claim_type=ClaimType.factual,
                confidence=_conf(m.get("confidence")),
                citations=cites, unverified=not cites,
                text=f"{m.get('name','')}: {m.get('what_it_does','')}",
            ))

        repos: list[RepoClaim] = []
        for i, r in enumerate(data.get("repos", []) or [], 1):
            cites = mk_cites(r.get("evidence"))
            repos.append(RepoClaim(
                claim_id=f"c_r{i:02d}", name=r.get("name", f"repo {i}"),
                does_well=r.get("does_well", ""), maturity=r.get("maturity", ""),
                license=r.get("license", ""),
                claim_type=ClaimType.factual, confidence=_conf(r.get("confidence")),
                citations=cites, unverified=not cites,
                text=f"{r.get('name','')} — {r.get('does_well','')}",
            ))

        benches: list[BenchmarkClaim] = []
        for i, b in enumerate(data.get("benchmarks", []) or [], 1):
            cites = mk_cites(b.get("evidence"))
            leaders = []
            for ld in b.get("leaders", []) or []:
                lcites = mk_cites(ld.get("evidence"))
                leaders.append(BenchmarkLeader(
                    system=ld.get("system", ""), score=str(ld.get("score", "")),
                    as_of=ld.get("as_of"), citations=lcites, unverified=not lcites,
                ))
            benches.append(BenchmarkClaim(
                claim_id=f"c_b{i:02d}", name=b.get("name", f"benchmark {i}"),
                leaders=leaders, claim_type=ClaimType.factual,
                confidence=_conf(b.get("confidence")),
                citations=cites, unverified=not cites,
                text=f"{b.get('name','')}",
            ))

        synth = Synthesis()
        s = data.get("synthesis", {}) or {}
        for i, c in enumerate(s.get("combine", []) or [], 1):
            synth.combine.append(SynthesisClaim(
                claim_id=f"c_s{i:02d}", text=c.get("text", ""),
                claim_type=ClaimType.evaluative, confidence=_conf(c.get("confidence")),
                citations=mk_cites(c.get("evidence")),
                rests_on=c.get("rests_on", []) or [],
            ))
        na = s.get("novel_angle")
        if na and na.get("text"):
            synth.novel_angle = SynthesisClaim(
                claim_id="c_na", text=na.get("text", ""),
                claim_type=ClaimType.speculative, confidence=Confidence.low,
                citations=mk_cites(na.get("evidence")),
                rests_on=na.get("rests_on", []) or [],
            )
        for i, g in enumerate(s.get("gaps", []) or [], 1):
            synth.gaps.append(SynthesisClaim(
                claim_id=f"c_g{i:02d}", text=g.get("text", ""),
                claim_type=ClaimType.evaluative, confidence=_conf(g.get("confidence")),
                citations=mk_cites(g.get("evidence")),
                rests_on=g.get("rests_on", []) or [],
            ))

        cnv = []
        for u in data.get("could_not_verify", []) or []:
            if isinstance(u, dict) and u.get("topic"):
                cnv.append(Unverifiable(topic=u.get("topic", ""), reason=u.get("reason", "")))

        brief = Brief(
            brief_id=brief_id, run=run, problem=problem,
            framing=data.get("problem_framing", f"Reconnaissance for: {problem.raw}"),
            methods=methods, repos=repos, benchmarks=benches, synthesis=synth,
            citations=cf.citations,
            confidence_notes=data.get("confidence_notes", ""),
            could_not_verify=cnv,
        )
        brief.render_markers = cf.marker_map
        return brief

    def _render_sources(self, records: list[EvidenceRecord], cap: int = 2500) -> str:
        blocks = []
        for r in records:
            text = r.extracted_text.strip().replace("\r", "")
            if len(text) > cap:
                text = text[:cap] + " …[truncated]"
            blocks.append(
                f"### SOURCE {r.source_id}\n"
                f"type: {r.source_type.value} | url: {r.canonical_url} | "
                f"published: {r.published_at or 'unknown'}\n"
                f"title: {r.title}\n---\n{text}\n"
            )
        return "\n".join(blocks)


def _conf(v) -> Confidence:
    try:
        return Confidence(str(v).lower())
    except Exception:
        return Confidence.medium


_LLM_SYSTEM = """You are a research-reconnaissance synthesiser. You are given a problem \
and a set of SOURCES that were actually fetched. Your job is to survey the field across \
the sources, not summarise one.

ABSOLUTE RULES:
- Use ONLY the provided sources. Do not use outside knowledge for any factual claim.
- For every claim you must attach evidence as a list of {"source_id","quote"} where the \
quote is COPIED VERBATIM (character for character) from that source's text. Never \
paraphrase inside a quote. Never invent a number, title, author, date, score, or URL.
- If you cannot support a claim with a verbatim quote from a provided source, omit the \
claim or list it under could_not_verify. A dropped claim is better than a fabricated one.
- Prefer primary sources. Note trade-offs honestly. Date things where the source gives a date.

Return ONLY a JSON object, no prose, with this shape:
{
  "problem_framing": "string",
  "methods": [{"name","what_it_does","tradeoffs","confidence":"high|medium|low",
               "evidence":[{"source_id","quote","locator"?}]}],
  "repos": [{"name","does_well","maturity","license","confidence",
             "evidence":[{"source_id","quote"}]}],
  "benchmarks": [{"name","confidence","evidence":[{"source_id","quote"}],
                  "leaders":[{"system","score","as_of","evidence":[{"source_id","quote"}]}]}],
  "synthesis": {
     "combine":[{"text","confidence","rests_on":["claim_id"],"evidence":[{"source_id","quote"}]}],
     "novel_angle":{"text","rests_on":[],"evidence":[{"source_id","quote"}]},
     "gaps":[{"text","confidence","evidence":[{"source_id","quote"}]}]
  },
  "confidence_notes":"string",
  "could_not_verify":[{"topic","reason"}]
}"""

_LLM_USER_TEMPLATE = """PROBLEM:
{problem}

SOURCES (fetched this run — cite by source_id, quote verbatim):
{sources}
"""
