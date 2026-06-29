"""Data model for frontier-recon.

Design invariant: **claims are data, prose is a render.**

Every factual/evaluative assertion that reaches the brief is a structured object
carrying its citation ids. The markdown brief is *rendered from* these objects; it
is never the source of truth. This is what makes the anti-hallucination guard a
deterministic check (see ``guard.py``) rather than an LLM judgement call.

A citation is only valid if it resolves to an ``EvidenceRecord`` that was actually
fetched in *this* run (URL + raw bytes + sha256 + in-window timestamp) AND its
``quote`` is a verbatim substring of that evidence's extracted text. No source ->
the claim is dropped or marked ``unverified``.
"""

from __future__ import annotations

import unicodedata
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


# --------------------------------------------------------------------------- #
# Text normalisation — used identically by the evidence store, the synthesiser #
# and the guard so that the "quote is a verbatim substring" check is robust to #
# whitespace / unicode noise but not trivially defeatable.                     #
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    """NFKC + casefold + whitespace-collapse. Applied to BOTH sides of the
    substring check, so it widens matches consistently without letting a
    fabricated quote through (the words still have to be present, in order)."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())
    return text.casefold()


# --------------------------------------------------------------------------- #
# Enums                                                                         #
# --------------------------------------------------------------------------- #
class SourceType(str, Enum):
    arxiv = "arxiv"
    github = "github"
    web = "web"
    leaderboard = "leaderboard"
    provider_card = "provider_card"
    paperswithcode = "paperswithcode"
    other = "other"


class ClaimType(str, Enum):
    factual = "factual"          # "X exists / X reports Y"
    quantitative = "quantitative"  # a number: score, stars, date
    evaluative = "evaluative"    # a judgement built from cited facts (synthesis)
    speculative = "speculative"  # candidate novel angle; must rest on cited facts


class Confidence(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class RunStatus(str, Enum):
    complete = "complete"    # full pipeline ran within budget
    partial = "partial"      # some stages ran; budget/time cut others short
    degraded = "degraded"    # ran with reduced capability (e.g. no LLM, no search keys)
    failed = "failed"        # produced no usable brief


# --------------------------------------------------------------------------- #
# Evidence — the audit substrate. Citations point INTO this; nothing else is    #
# citable.                                                                       #
# --------------------------------------------------------------------------- #
class Snippet(BaseModel):
    snippet_id: str
    text: str                      # exact substring of the parent extracted_text
    char_span: tuple[int, int] | None = None
    sha256: str


class EvidenceScores(BaseModel):
    relevance: float = 0.0
    recency: float = 0.0
    credibility: float = 0.0
    rank: int = 0


class EvidenceRecord(BaseModel):
    """One fetched source. Persisted to the evidence store as JSON + raw bytes."""

    source_id: str                 # stable, content/url-derived
    url: str
    canonical_url: str
    title: str = ""
    source_type: SourceType = SourceType.other
    fetch_method: str = ""         # firecrawl | tavily | web_fetch | arxiv_api | github_api | pwc_api
    http_status: int | None = None
    fetched_at: str                # ISO-8601 UTC, must fall inside the run window
    run_id: str
    content_sha256: str            # sha256 of the bytes at raw_path
    raw_path: str                  # path (relative to store root) to raw fetched bytes
    extracted_text: str            # clean text we actually read & cite against
    snippets: list[Snippet] = Field(default_factory=list)
    scores: EvidenceScores = Field(default_factory=EvidenceScores)
    published_at: str | None = None
    dedup_of: str | None = None    # canonical source_id if this was merged away

    def normalized_text(self) -> str:
        return normalize(self.extracted_text)


# --------------------------------------------------------------------------- #
# Citations & claims                                                            #
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    citation_id: str
    source_id: str                 # must resolve to an EvidenceRecord
    snippet_id: str | None = None
    quote: str                     # must be a verbatim (normalized) substring of source
    locator: str | None = None     # e.g. "§4.2", "Table 3", "README"


class EntailmentVerdict(BaseModel):
    """Tier-3 (advisory) semantic check: does the cited quote actually SUPPORT the
    claim? Annotated onto claims; never fails the build."""

    supports: bool
    score: float                   # 0.0 (contradicts/irrelevant) .. 1.0 (fully supports)
    rationale: str = ""
    judge_model: str = ""
    weak: bool = False             # score < threshold -> flagged weakly-supported


class Claim(BaseModel):
    """Base for every assertion-bearing object in the brief.

    The guard's hard rule: ``citations`` is non-empty OR ``unverified`` is True.
    """

    claim_id: str
    text: str
    claim_type: ClaimType = ClaimType.factual
    confidence: Confidence = Confidence.medium
    citations: list[str] = Field(default_factory=list)  # citation_ids
    unverified: bool = False
    # For evaluative/speculative claims: provenance chain to other claim_ids whose
    # cited facts this judgement is built on.
    rests_on: list[str] = Field(default_factory=list)
    # Tier-3 advisory annotation (populated only when the entailment judge runs).
    entailment: EntailmentVerdict | None = None


class MethodClaim(Claim):
    name: str
    what_it_does: str = ""
    tradeoffs: str = ""


class RepoClaim(Claim):
    name: str                      # e.g. "org/repo"
    does_well: str = ""
    maturity: str = ""             # stars / last-commit / release cadence (each a quantitative claim)
    license: str = ""


class BenchmarkLeader(BaseModel):
    system: str
    score: str
    as_of: str | None = None
    citations: list[str] = Field(default_factory=list)
    unverified: bool = False


class BenchmarkClaim(Claim):
    name: str
    leaders: list[BenchmarkLeader] = Field(default_factory=list)


class SynthesisClaim(Claim):
    """combine / novel_angle / gap entries. Always evaluative or speculative and
    must reference the factual claim_ids it rests on via ``rests_on``."""


class Synthesis(BaseModel):
    combine: list[SynthesisClaim] = Field(default_factory=list)
    novel_angle: SynthesisClaim | None = None
    gaps: list[SynthesisClaim] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Run metadata, recency, unverifiable items                                     #
# --------------------------------------------------------------------------- #
class Knobs(BaseModel):
    depth: str = "standard"        # quick | standard | deep
    recency_window_days: int = 365
    max_sources: int = 24
    # Hard caps — the pipeline degrades gracefully rather than overrunning these.
    budget_usd: float = 1.0
    max_wall_seconds: int = 240
    max_fetches: int = 40
    strict: bool = False           # strict=True drops unverifiable claims instead of flagging
    entailment: bool = True        # run the Tier-3 advisory entailment judge if an LLM is available
    entailment_threshold: float = 0.5  # score below this -> claim flagged weakly-supported


class ProviderInfo(BaseModel):
    name: str
    role: str                      # search | fetch | synthesis
    model: str | None = None
    version: str | None = None


class CostReport(BaseModel):
    usd: float = 0.0
    tokens: int = 0
    fetches: int = 0
    searches: int = 0
    wall_seconds: float = 0.0


class RunInfo(BaseModel):
    run_id: str
    tool_version: str
    started_at: str
    ended_at: str | None = None
    providers: list[ProviderInfo] = Field(default_factory=list)
    knobs: Knobs = Field(default_factory=Knobs)
    cost: CostReport = Field(default_factory=CostReport)
    status: RunStatus = RunStatus.complete
    degradation_notes: list[str] = Field(default_factory=list)


class Problem(BaseModel):
    raw: str
    normalized: str = ""
    subqueries: list[str] = Field(default_factory=list)


class Recency(BaseModel):
    newest_source: str | None = None
    oldest_source: str | None = None
    staleness_warning: str = (
        "This field moves fast. Treat this brief as stale ~30 days after generation."
    )


class Unverifiable(BaseModel):
    topic: str
    reason: str
    attempted_sources: list[str] = Field(default_factory=list)


class EvidenceManifest(BaseModel):
    count: int = 0
    source_ids: list[str] = Field(default_factory=list)
    evidence_dir: str = "evidence"
    merkle_root: str | None = None


# --------------------------------------------------------------------------- #
# The brief                                                                     #
# --------------------------------------------------------------------------- #
class Brief(BaseModel):
    schema_version: str = SCHEMA_VERSION
    brief_id: str
    run: RunInfo
    problem: Problem

    framing: str = ""                       # boilerplate-safe prose; assertions live in claims
    framing_claims: list[Claim] = Field(default_factory=list)
    methods: list[MethodClaim] = Field(default_factory=list)
    repos: list[RepoClaim] = Field(default_factory=list)
    benchmarks: list[BenchmarkClaim] = Field(default_factory=list)
    synthesis: Synthesis = Field(default_factory=Synthesis)

    recency: Recency = Field(default_factory=Recency)
    confidence_notes: str = ""
    could_not_verify: list[Unverifiable] = Field(default_factory=list)

    citations: list[Citation] = Field(default_factory=list)
    evidence_manifest: EvidenceManifest = Field(default_factory=EvidenceManifest)
    # Render metadata: marker ([S#]) -> citation_id. Persisted so the Tier-2 parity
    # guard can re-validate the markdown against the structured brief after the fact.
    render_markers: dict[str, str] = Field(default_factory=dict)
    # Filesystem locations written by a run (relative to the run dir). Informational.
    output_paths: dict[str, str] = Field(default_factory=dict)

    # --- convenience accessors used by the guard & renderer ---------------- #
    def all_claims(self) -> list[Claim]:
        out: list[Claim] = []
        out.extend(self.framing_claims)
        out.extend(self.methods)
        out.extend(self.repos)
        out.extend(self.benchmarks)
        out.extend(self.synthesis.combine)
        if self.synthesis.novel_angle:
            out.append(self.synthesis.novel_angle)
        out.extend(self.synthesis.gaps)
        return out

    def citation_by_id(self, cid: str) -> Optional[Citation]:
        for c in self.citations:
            if c.citation_id == cid:
                return c
        return None

    def claim_by_id(self, claim_id: str) -> Optional[Claim]:
        for c in self.all_claims():
            if c.claim_id == claim_id:
                return c
        return None


def brief_json_schema() -> dict:
    """JSON Schema for the brief — exported for the machine-readable sidecar and
    for Tier-0 schema validation in CI."""
    return Brief.model_json_schema()
