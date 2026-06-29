"""Retrieval: search across providers, dedup, rank, fetch into the evidence store.

Ranking prefers primary sources (papers, official repos, provider cards) over
aggregators/SEO, weights recency against the configured window, and uses provider
relevance signal plus query-term overlap. Everything is bounded by the BudgetTracker;
when budget/time runs low we stop fetching and let the pipeline mark the run partial.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from .budget import BudgetTracker
from .config import Settings
from .evidence import EvidenceStore, canonicalize_url
from .schema import EvidenceRecord, EvidenceScores, Knobs, SourceType
from .providers.base import SearchHit, FetchedDoc, utcnow_iso
from .providers.arxiv import ArxivProvider
from .providers.github import GitHubProvider
from .providers.paperswithcode import PapersWithCodeProvider
from .providers.tavily import TavilyProvider
from .providers.firecrawl import FirecrawlFetcher
from .providers.web import WebFetcher, DuckDuckGoProvider

# Credibility priors by source type (primary sources preferred over aggregators).
_CREDIBILITY = {
    SourceType.arxiv: 0.95,
    SourceType.provider_card: 0.95,
    SourceType.github: 0.9,
    SourceType.paperswithcode: 0.85,
    SourceType.leaderboard: 0.85,
    SourceType.web: 0.55,
    SourceType.other: 0.4,
}
_WORD = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievalResult:
    records: list[EvidenceRecord]
    notes: list[str]
    providers_used: list[str]


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


def _recency_score(published_at: str | None, window_days: int) -> float:
    if not published_at:
        return 0.3  # unknown date -> mild penalty, not zero
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d", "%Y-%m"):
        try:
            dt = datetime.strptime(published_at[:len(fmt) + 6], fmt)
            break
        except ValueError:
            dt = None
    if dt is None:
        try:
            dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError:
            return 0.3
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age_days = (datetime.now(timezone.utc) - dt).days
    if age_days < 0:
        return 1.0
    # exponential decay with half-life = window/2
    half = max(1, window_days // 2)
    return math.exp(-age_days / half)


def _relevance_score(hit: SearchHit, query_terms: set[str]) -> float:
    text_terms = _terms(f"{hit.title} {hit.snippet}")
    overlap = len(query_terms & text_terms) / max(1, len(query_terms))
    provider_signal = min(1.0, hit.score) if hit.score else 0.0
    return 0.6 * overlap + 0.4 * provider_signal


class Retriever:
    def __init__(self, settings: Settings, knobs: Knobs, budget: BudgetTracker):
        self.settings = settings
        self.knobs = knobs
        self.budget = budget
        ua = settings.user_agent
        to = settings.http_timeout
        keys = settings.keys
        # Search providers: keyed first, then keyless fallbacks (always on).
        self.search_providers = [
            p for p in [
                TavilyProvider(keys.tavily, to, ua),
                ArxivProvider(to, ua),
                GitHubProvider(keys.github, to, ua),
                PapersWithCodeProvider(to, ua),
                DuckDuckGoProvider(to, ua),
            ] if p.available()
        ]
        # Fetchers: Firecrawl when keyed, else plain web fetch.
        self.firecrawl = FirecrawlFetcher(keys.firecrawl, max(to, 45.0), ua)
        self.web = WebFetcher(to, ua)

    def providers_used(self) -> list[str]:
        used = [p.name for p in self.search_providers]
        used.append("firecrawl" if self.firecrawl.available() else "web")
        return used

    # ----------------------------------------------------------------------- #
    def retrieve(self, queries: list[str], store: EvidenceStore) -> RetrievalResult:
        notes: list[str] = []
        query_terms = _terms(" ".join(queries))
        hits: dict[str, SearchHit] = {}  # canonical url -> best hit

        per_query_k = max(4, self.knobs.max_sources // max(1, len(queries)))
        for q in queries:
            for prov in self.search_providers:
                if self.budget.over_time():
                    notes.append("time cap reached during search; stopping early")
                    break
                try:
                    results = prov.search(q, per_query_k)
                    self.budget.note_search(
                        "tavily_search" if prov.name == "tavily" else f"{prov.name}_api")
                except Exception as e:  # provider hiccup -> note & continue
                    notes.append(f"search provider {prov.name} failed: {type(e).__name__}")
                    continue
                for h in results:
                    if not h.url:
                        continue
                    cu = canonicalize_url(h.url)
                    cur = hits.get(cu)
                    h.score = _relevance_score(h, query_terms)
                    if cur is None or h.score > cur.score:
                        hits[cu] = h
            if self.budget.over_time():
                break

        if not hits:
            notes.append("no search hits returned by any provider")
            return RetrievalResult([], notes, self.providers_used())

        # Rank: combined of relevance, recency, credibility.
        ranked = sorted(
            hits.values(),
            key=lambda h: self._combined(h, query_terms),
            reverse=True,
        )

        records: list[EvidenceRecord] = []
        for rank, hit in enumerate(ranked):
            if len(records) >= self.knobs.max_sources:
                break
            if not self.budget.can_fetch():
                notes.append("budget/time cap reached during fetch; brief is partial")
                break
            doc = self._fetch(hit)
            if doc is None or not doc.extracted_text.strip():
                continue
            rec = store.add(
                url=doc.url,
                raw_bytes=doc.raw_bytes,
                extracted_text=doc.extracted_text,
                source_type=doc.source_type,
                fetch_method=doc.fetch_method,
                fetched_at=utcnow_iso(),
                title=doc.title or hit.title,
                http_status=doc.http_status,
                published_at=doc.published_at or hit.published_at,
                scores=EvidenceScores(
                    relevance=round(_relevance_score(hit, query_terms), 3),
                    recency=round(_recency_score(doc.published_at or hit.published_at,
                                                 self.knobs.recency_window_days), 3),
                    credibility=_CREDIBILITY.get(doc.source_type, 0.4),
                    rank=rank,
                ),
                ext=doc.ext,
            )
            self.budget.note_fetch(doc.fetch_method)
            if rec not in records:
                records.append(rec)

        if not records:
            notes.append("search returned hits but no source could be fetched")
        return RetrievalResult(records, notes, self.providers_used())

    # ----------------------------------------------------------------------- #
    def _combined(self, hit: SearchHit, query_terms: set[str]) -> float:
        rel = _relevance_score(hit, query_terms)
        rec = _recency_score(hit.published_at, self.knobs.recency_window_days)
        cred = _CREDIBILITY.get(hit.source_type, 0.4)
        return 0.5 * rel + 0.2 * rec + 0.3 * cred

    def _fetch(self, hit: SearchHit) -> FetchedDoc | None:
        # Adapters that already carry citable text don't need a second HTTP round-trip.
        if hit.origin == "arxiv":
            return ArxivProvider(self.settings.http_timeout, self.settings.user_agent).fetch_abstract(hit)
        if hit.origin == "github":
            return GitHubProvider(self.settings.keys.github, self.settings.http_timeout,
                                  self.settings.user_agent).fetch_repo(hit)
        if hit.origin == "paperswithcode":
            return PapersWithCodeProvider(self.settings.http_timeout,
                                          self.settings.user_agent).fetch_entry(hit)
        # Generic URL: prefer Firecrawl, fall back to plain fetch.
        if self.firecrawl.available():
            doc = self.firecrawl.fetch(hit.url)
            if doc is not None:
                return doc
        return self.web.fetch(hit.url)
