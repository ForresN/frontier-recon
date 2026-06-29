"""Firecrawl fetch/extract adapter (keyed).

Returns clean markdown for a URL, which makes for higher-quality, more reliably
quotable evidence than the dependency-free HTML extractor. Falls back to None on any
error so the pipeline can use the plain WebFetcher instead.
"""

from __future__ import annotations

from .base import FetchedDoc, FetchProvider, new_client
from .web import _classify

FIRECRAWL_SCRAPE = "https://api.firecrawl.dev/v1/scrape"


class FirecrawlFetcher(FetchProvider):
    name = "firecrawl"
    role = "fetch"

    def __init__(self, api_key: str | None, timeout: float = 45.0,
                 user_agent: str = "frontier-recon/0.1"):
        self.api_key = api_key
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return bool(self.api_key)

    def fetch(self, url: str) -> FetchedDoc | None:
        if not self.api_key:
            return None
        try:
            with new_client(self.timeout, self.user_agent) as client:
                resp = client.post(
                    FIRECRAWL_SCRAPE,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
        except Exception:
            return None
        doc = data.get("data") or {}
        md = doc.get("markdown") or ""
        if not md.strip():
            return None
        meta = doc.get("metadata") or {}
        title = meta.get("title") or ""
        return FetchedDoc(
            url=url,
            raw_bytes=md.encode("utf-8"),
            extracted_text=md,
            title=title,
            http_status=meta.get("statusCode", 200),
            source_type=_classify(url),
            fetch_method="firecrawl",
            published_at=meta.get("publishedDate") or meta.get("modifiedTime"),
            ext=".md",
        )
