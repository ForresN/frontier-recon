"""Papers-with-Code adapter (keyless).

Queries the public PwC API for benchmark / leaderboard signal. The API is best-
effort and occasionally rate-limits or changes shape; failures degrade silently and
are noted by the pipeline rather than fabricated around.
"""

from __future__ import annotations

import json

from .base import FetchedDoc, SearchHit, SearchProvider, new_client
from ..schema import SourceType

PWC_SEARCH = "https://paperswithcode.com/api/v1/search/"


class PapersWithCodeProvider(SearchProvider):
    name = "paperswithcode"
    role = "search"

    def __init__(self, timeout: float = 30.0, user_agent: str = "frontier-recon/0.1"):
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return True  # keyless

    def search(self, query: str, k: int = 6) -> list[SearchHit]:
        hits: list[SearchHit] = []
        try:
            with new_client(self.timeout, self.user_agent) as client:
                resp = client.get(PWC_SEARCH, params={"q": query})
                if resp.status_code != 200:
                    return hits
                data = resp.json()
        except Exception:
            return hits
        for item in (data.get("results") or [])[:k]:
            paper = item.get("paper") or {}
            url = paper.get("url_abs") or paper.get("url_pdf") or ""
            title = paper.get("title") or item.get("name") or ""
            abstract = (paper.get("abstract") or "")[:400]
            if not url:
                continue
            hit = SearchHit(
                url=url, title=title, snippet=abstract,
                source_type=SourceType.paperswithcode,
                published_at=paper.get("published"), origin=self.name,
            )
            hit._raw = item  # type: ignore[attr-defined]
            hits.append(hit)
        return hits

    def fetch_entry(self, hit: SearchHit) -> FetchedDoc:
        raw_obj = getattr(hit, "_raw", {"title": hit.title, "url": hit.url})
        text = f"{hit.title}\n\n{hit.snippet}".strip()
        raw = json.dumps(raw_obj, indent=2, sort_keys=True).encode("utf-8")
        payload = (text + "\n\n--- raw pwc json ---\n").encode("utf-8") + raw
        return FetchedDoc(
            url=hit.url, raw_bytes=payload, extracted_text=text, title=hit.title,
            http_status=200, source_type=SourceType.paperswithcode,
            fetch_method="pwc_api", published_at=hit.published_at, ext=".json",
        )
