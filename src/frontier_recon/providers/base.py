"""Shared provider types & HTTP helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

from ..schema import SourceType


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class SearchHit:
    url: str
    title: str = ""
    snippet: str = ""
    source_type: SourceType = SourceType.web
    published_at: str | None = None
    score: float = 0.0
    origin: str = ""               # which provider produced this hit


@dataclass
class FetchedDoc:
    url: str
    raw_bytes: bytes
    extracted_text: str
    title: str = ""
    http_status: int | None = None
    source_type: SourceType = SourceType.web
    fetch_method: str = "web_fetch"
    published_at: str | None = None
    ext: str = ".bin"


class SearchProvider:
    name = "base-search"
    role = "search"

    def available(self) -> bool:
        return False

    def search(self, query: str, k: int = 8) -> list[SearchHit]:  # pragma: no cover
        raise NotImplementedError


class FetchProvider:
    name = "base-fetch"
    role = "fetch"

    def available(self) -> bool:
        return False

    def fetch(self, url: str) -> FetchedDoc | None:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# HTML -> text extraction (dependency-free). Good enough for ranking & citing;  #
# Firecrawl is used when present for cleaner markdown extraction.               #
# --------------------------------------------------------------------------- #
_SCRIPT_STYLE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n\s*\n\s*\n+")

_ENTITIES = {
    "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'",
    "&apos;": "'", "&nbsp;": " ",
}


def _unescape(text: str) -> str:
    for k, v in _ENTITIES.items():
        text = text.replace(k, v)
    return text


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, plain_text). Intentionally simple & deterministic."""
    title_m = _TITLE.search(html)
    title = _unescape(_TAG.sub("", title_m.group(1)).strip()) if title_m else ""
    body = _SCRIPT_STYLE.sub(" ", html)
    body = re.sub(r"</(p|div|li|h[1-6]|tr|br|section|article)\s*>", "\n", body, flags=re.I)
    body = re.sub(r"<br\s*/?>", "\n", body, flags=re.I)
    body = _TAG.sub(" ", body)
    body = _unescape(body)
    body = _WS.sub(" ", body)
    body = _NL.sub("\n\n", body)
    return title, body.strip()


def new_client(timeout: float, user_agent: str) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": user_agent, "Accept": "*/*"},
    )
