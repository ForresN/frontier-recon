"""Tavily search adapter (keyed)."""

from __future__ import annotations

from .base import SearchHit, SearchProvider, new_client
from ..schema import SourceType

TAVILY_SEARCH = "https://api.tavily.com/search"


class TavilyProvider(SearchProvider):
    name = "tavily"
    role = "search"

    def __init__(self, api_key: str | None, timeout: float = 30.0,
                 user_agent: str = "frontier-recon/0.1"):
        self.api_key = api_key
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        if not self.api_key:
            return []
        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": k,
            "search_depth": "advanced",
            "include_answer": False,
            "include_raw_content": False,
        }
        hits: list[SearchHit] = []
        try:
            with new_client(self.timeout, self.user_agent) as client:
                resp = client.post(TAVILY_SEARCH, json=payload)
                if resp.status_code != 200:
                    return hits
                data = resp.json()
        except Exception:
            return hits
        for r in data.get("results", [])[:k]:
            hits.append(SearchHit(
                url=r.get("url", ""),
                title=r.get("title", ""),
                snippet=(r.get("content") or "")[:400],
                source_type=SourceType.web,
                published_at=r.get("published_date"),
                score=float(r.get("score") or 0.0),
                origin=self.name,
            ))
        return hits
