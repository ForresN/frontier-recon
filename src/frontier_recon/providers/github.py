"""GitHub adapter (keyless, optional token raises rate limits).

Searches repositories via the GitHub REST API and builds an auditable, verbatim-
quotable evidence text from the structured fields (name, description, stars, license,
pushed_at). The raw API JSON is preserved as the raw bytes for audit.
"""

from __future__ import annotations

import json

from .base import FetchedDoc, SearchHit, SearchProvider, new_client
from ..schema import SourceType

GITHUB_SEARCH = "https://api.github.com/search/repositories"


def _evidence_text(repo: dict) -> str:
    """Deterministic, line-oriented text whose lines are safe to quote verbatim."""
    lic = (repo.get("license") or {})
    lines = [
        f"Repository: {repo.get('full_name', '')}",
        f"Description: {repo.get('description') or '(none)'}",
        f"Stars: {repo.get('stargazers_count', 0)}",
        f"Forks: {repo.get('forks_count', 0)}",
        f"Open issues: {repo.get('open_issues_count', 0)}",
        f"License: {lic.get('spdx_id') or lic.get('name') or 'unknown'}",
        f"Language: {repo.get('language') or 'unknown'}",
        f"Last pushed: {repo.get('pushed_at') or 'unknown'}",
        f"Created: {repo.get('created_at') or 'unknown'}",
        f"Archived: {repo.get('archived', False)}",
        f"URL: {repo.get('html_url', '')}",
        f"Topics: {', '.join(repo.get('topics', []) or [])}",
    ]
    return "\n".join(lines)


class GitHubProvider(SearchProvider):
    name = "github"
    role = "search"

    def __init__(self, token: str | None = None, timeout: float = 30.0,
                 user_agent: str = "frontier-recon/0.1"):
        self.token = token
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return True  # keyless; token only raises rate limits

    def _headers(self) -> dict:
        h = {"Accept": "application/vnd.github+json", "User-Agent": self.user_agent}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        params = {"q": query, "sort": "stars", "order": "desc", "per_page": k}
        hits: list[SearchHit] = []
        with new_client(self.timeout, self.user_agent) as client:
            resp = client.get(GITHUB_SEARCH, params=params, headers=self._headers())
            if resp.status_code != 200:
                return hits
            data = resp.json()
            for repo in data.get("items", [])[:k]:
                hits.append(SearchHit(
                    url=repo.get("html_url", ""),
                    title=repo.get("full_name", ""),
                    snippet=(repo.get("description") or "")[:300],
                    source_type=SourceType.github,
                    published_at=repo.get("pushed_at"),
                    origin=self.name,
                ))
                hit = hits[-1]
                hit._repo = repo  # type: ignore[attr-defined]  # stash for fetch
        return hits

    def fetch_repo(self, hit: SearchHit) -> FetchedDoc:
        repo = getattr(hit, "_repo", None) or {"full_name": hit.title, "html_url": hit.url,
                                               "description": hit.snippet}
        text = _evidence_text(repo)
        raw = json.dumps(repo, indent=2, sort_keys=True).encode("utf-8")
        # Evidence text must be what we cite against -> store the line-text, but keep
        # the JSON as raw bytes for audit. We embed the line-text at the top of the
        # raw payload so re-hash stays stable and the cited text is provably present.
        raw_payload = (text + "\n\n--- raw api json ---\n").encode("utf-8") + raw
        return FetchedDoc(
            url=hit.url,
            raw_bytes=raw_payload,
            extracted_text=text,
            title=hit.title,
            http_status=200,
            source_type=SourceType.github,
            fetch_method="github_api",
            published_at=hit.published_at,
            ext=".json",
        )
