"""Generic web fetch + a keyless search fallback (DuckDuckGo HTML).

The fetcher is used directly on URLs surfaced by any search provider. The DDG
fallback gives *some* general web coverage when no paid search key is present; it is
best-effort and clearly weaker than Tavily.
"""

from __future__ import annotations

import re
from urllib.parse import unquote, urlparse

from .base import (
    FetchedDoc,
    SearchHit,
    SearchProvider,
    FetchProvider,
    html_to_text,
    new_client,
)
from ..schema import SourceType

DDG_HTML = "https://html.duckduckgo.com/html/"
_DDG_RESULT = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>', re.S | re.I
)
_DDG_SNIPPET = re.compile(r'class="result__snippet"[^>]*>(?P<snip>.*?)</a>', re.S | re.I)
_TAG = re.compile(r"<[^>]+>")


def _classify(url: str) -> SourceType:
    host = (urlparse(url).hostname or "").lower()
    if "arxiv.org" in host:
        return SourceType.arxiv
    if "github.com" in host:
        return SourceType.github
    if "paperswithcode.com" in host:
        return SourceType.paperswithcode
    if any(h in host for h in ("openai.com", "anthropic.com", "ai.meta.com",
                               "deepmind", "mistral.ai", "cohere.com", "huggingface.co")):
        return SourceType.provider_card
    return SourceType.web


class WebFetcher(FetchProvider):
    name = "web"
    role = "fetch"

    def __init__(self, timeout: float = 30.0, user_agent: str = "frontier-recon/0.1",
                 max_bytes: int = 4_000_000):
        self.timeout = timeout
        self.user_agent = user_agent
        self.max_bytes = max_bytes

    def available(self) -> bool:
        return True

    def fetch(self, url: str) -> FetchedDoc | None:
        try:
            with new_client(self.timeout, self.user_agent) as client:
                resp = client.get(url)
                raw = resp.content[: self.max_bytes]
                ctype = resp.headers.get("content-type", "")
                if "html" in ctype or raw[:200].lstrip().lower().startswith(b"<!doctype")\
                        or b"<html" in raw[:500].lower():
                    title, text = html_to_text(raw.decode("utf-8", "replace"))
                    ext = ".html"
                else:
                    text = raw.decode("utf-8", "replace")
                    title = ""
                    ext = ".txt"
                return FetchedDoc(
                    url=url, raw_bytes=raw, extracted_text=text, title=title,
                    http_status=resp.status_code, source_type=_classify(url),
                    fetch_method="web_fetch", ext=ext,
                )
        except Exception:
            return None


class DuckDuckGoProvider(SearchProvider):
    name = "duckduckgo"
    role = "search"

    def __init__(self, timeout: float = 30.0, user_agent: str = "frontier-recon/0.1"):
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return True  # keyless, best-effort

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        hits: list[SearchHit] = []
        try:
            with new_client(self.timeout, self.user_agent) as client:
                resp = client.post(DDG_HTML, data={"q": query})
                if resp.status_code != 200:
                    return hits
                html = resp.text
        except Exception:
            return hits
        snippets = _DDG_SNIPPET.findall(html)
        for i, m in enumerate(_DDG_RESULT.finditer(html)):
            if len(hits) >= k:
                break
            href = m.group("href")
            # DDG wraps targets in a redirect; unwrap uddg= param when present
            mu = re.search(r"uddg=([^&]+)", href)
            target = unquote(mu.group(1)) if mu else href
            if not target.startswith("http"):
                continue
            title = _TAG.sub("", m.group("title")).strip()
            snip = _TAG.sub("", snippets[i]).strip() if i < len(snippets) else ""
            hits.append(SearchHit(
                url=target, title=title, snippet=snip[:300],
                source_type=_classify(target), origin=self.name,
            ))
        return hits
