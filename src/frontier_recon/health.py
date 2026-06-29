"""Provider connectivity probes — `frontier-recon doctor`.

Each probe makes the smallest possible authenticated call and reports ok / status /
latency, never exposing the key. Used to verify configuration before a run and to
diagnose degraded runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from .config import Settings


@dataclass
class ProbeResult:
    name: str
    configured: bool
    ok: bool
    status: int | None
    latency_ms: int | None
    detail: str

    def line(self) -> str:
        if not self.configured:
            return f"  {self.name:14} —  not configured (skipped)"
        mark = "OK " if self.ok else "FAIL"
        lat = f"{self.latency_ms}ms" if self.latency_ms is not None else "-"
        code = self.status if self.status is not None else "-"
        return f"  {self.name:14} {mark} [{code}] {lat:>7}  {self.detail}"


def _timed(fn):
    t0 = time.monotonic()
    try:
        status, detail = fn()
        ok = status is not None and 200 <= status < 300
        return ok, status, int((time.monotonic() - t0) * 1000), detail
    except Exception as e:  # network/timeout/etc — report, never crash
        return False, None, int((time.monotonic() - t0) * 1000), f"{type(e).__name__}: {e}"


def _client(timeout: float = 20.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=True)


def probe_tavily(key: str) -> tuple[int, str]:
    with _client() as c:
        r = c.post("https://api.tavily.com/search",
                   json={"api_key": key, "query": "test", "max_results": 1})
        n = len((r.json() or {}).get("results", [])) if r.status_code == 200 else 0
        return r.status_code, f"{n} result(s)"


def probe_firecrawl(key: str) -> tuple[int, str]:
    with _client(30.0) as c:
        r = c.post("https://api.firecrawl.dev/v1/scrape",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"url": "https://example.com", "formats": ["markdown"]})
        ok = bool(((r.json() or {}).get("data") or {}).get("markdown")) if r.status_code == 200 else False
        return r.status_code, "scrape ok" if ok else "no markdown"


def probe_anthropic(key: str, model: str) -> tuple[int, str]:
    with _client(30.0) as c:
        r = c.post("https://api.anthropic.com/v1/messages",
                   headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                            "content-type": "application/json"},
                   json={"model": model, "max_tokens": 4,
                         "messages": [{"role": "user", "content": "ping"}]})
        m = (r.json() or {}).get("model", "") if r.status_code == 200 else r.text[:80]
        return r.status_code, f"model={m}"


def probe_github(token: str) -> tuple[int, str]:
    with _client() as c:
        r = c.get("https://api.github.com/rate_limit",
                  headers={"Authorization": f"Bearer {token}",
                           "Accept": "application/vnd.github+json"})
        if r.status_code == 200:
            core = (r.json().get("resources", {}).get("core", {}))
            return r.status_code, f"core remaining {core.get('remaining','?')}/{core.get('limit','?')}"
        return r.status_code, r.text[:80]


def probe_openai(key: str) -> tuple[int, str]:
    with _client() as c:
        r = c.get("https://api.openai.com/v1/models",
                  headers={"Authorization": f"Bearer {key}"})
        n = len((r.json() or {}).get("data", [])) if r.status_code == 200 else 0
        return r.status_code, f"{n} models visible"


def probe_openrouter(key: str) -> tuple[int, str]:
    with _client() as c:
        r = c.get("https://openrouter.ai/api/v1/key",
                  headers={"Authorization": f"Bearer {key}"})
        if r.status_code == 200:
            d = (r.json() or {}).get("data", {})
            return r.status_code, f"label={d.get('label','?')} usage={d.get('usage','?')}"
        return r.status_code, r.text[:80]


def probe_perplexity(key: str) -> tuple[int, str]:
    with _client(30.0) as c:
        r = c.post("https://api.perplexity.ai/chat/completions",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"model": "sonar", "max_tokens": 16,
                         "messages": [{"role": "user", "content": "ping"}]})
        return r.status_code, "chat ok" if r.status_code == 200 else r.text[:80]


def check_all(settings: Settings | None = None) -> list[ProbeResult]:
    s = settings or Settings.load()
    k = s.keys
    specs = [
        ("tavily", k.tavily, lambda: probe_tavily(k.tavily)),
        ("firecrawl", k.firecrawl, lambda: probe_firecrawl(k.firecrawl)),
        ("anthropic", k.anthropic, lambda: probe_anthropic(k.anthropic, s.anthropic_model)),
        ("github", k.github, lambda: probe_github(k.github)),
        ("openai", k.openai, lambda: probe_openai(k.openai)),
        ("openrouter", k.openrouter, lambda: probe_openrouter(k.openrouter)),
        ("perplexity", k.perplexity, lambda: probe_perplexity(k.perplexity)),
    ]
    results: list[ProbeResult] = []
    for name, key, fn in specs:
        if not key:
            results.append(ProbeResult(name, False, False, None, None, "no key"))
            continue
        ok, status, ms, detail = _timed(fn)
        results.append(ProbeResult(name, True, ok, status, ms, detail))
    return results
