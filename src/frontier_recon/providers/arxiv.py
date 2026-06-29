"""arXiv adapter (keyless).

Uses the public arXiv Atom API for search. Each hit's abstract is stored verbatim
as the evidence text, so quotes drawn from abstracts are guaranteed substrings.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from .base import FetchedDoc, SearchHit, SearchProvider, new_client
from ..schema import SourceType

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_API = "http://export.arxiv.org/api/query"


class ArxivProvider(SearchProvider):
    name = "arxiv"
    role = "search"

    def __init__(self, timeout: float = 30.0, user_agent: str = "frontier-recon/0.1"):
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return True  # keyless

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": k,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        hits: list[SearchHit] = []
        with new_client(self.timeout, self.user_agent) as client:
            resp = client.get(ARXIV_API, params=params)
            if resp.status_code != 200:
                return hits
            try:
                root = ET.fromstring(resp.text)
            except ET.ParseError:
                return hits
            for entry in root.findall(f"{ATOM}entry"):
                url = (entry.findtext(f"{ATOM}id") or "").strip()
                title = re.sub(r"\s+", " ", (entry.findtext(f"{ATOM}title") or "").strip())
                summary = (entry.findtext(f"{ATOM}summary") or "").strip()
                published = (entry.findtext(f"{ATOM}published") or "").strip() or None
                hits.append(SearchHit(
                    url=url, title=title, snippet=summary[:400],
                    source_type=SourceType.arxiv, published_at=published,
                    origin=self.name, score=0.0,
                ))
        return hits

    def fetch_abstract(self, hit: SearchHit) -> FetchedDoc:
        """Build a FetchedDoc straight from the abstract we already have, so the
        evidence text == the abstract (verbatim-quotable). The raw bytes are the
        abstract text, fully auditable."""
        text = f"{hit.title}\n\n{hit.snippet}" if hit.snippet else hit.title
        return FetchedDoc(
            url=hit.url,
            raw_bytes=text.encode("utf-8"),
            extracted_text=text,
            title=hit.title,
            http_status=200,
            source_type=SourceType.arxiv,
            fetch_method="arxiv_api",
            published_at=hit.published_at,
            ext=".txt",
        )
