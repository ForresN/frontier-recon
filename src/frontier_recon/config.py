"""Configuration & provider key discovery.

Keys come from the environment (never hard-coded, never committed). The module is
provider-agnostic: if a key is absent the corresponding adapter is simply skipped
and the run degrades gracefully to the keyless path (arXiv / GitHub / Papers-with-
Code / direct fetch).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

__version__ = "0.1.0"

_INLINE_COMMENT = re.compile(r"\s+#")


def _parse_env_value(val: str) -> str:
    """Parse a .env right-hand side: handle quotes and strip inline comments.

    API keys never contain whitespace, and dotenv convention treats whitespace+`#`
    as the start of an inline comment. So `tvly-abc   # web search` -> `tvly-abc`.
    Quoted values keep their literal contents (so a value *may* contain spaces/`#`).
    """
    val = val.strip()
    if val[:1] in ("'", '"'):
        q = val[0]
        end = val.find(q, 1)
        return val[1:end] if end != -1 else val[1:]
    # unquoted: cut at the first whitespace-preceded '#', then strip.
    return _INLINE_COMMENT.split(val, maxsplit=1)[0].strip()


def load_dotenv(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    """Minimal .env loader (no dependency). Walks up from ``path`` (or cwd) to find a
    ``.env`` file and copies its KEY=VALUE pairs into ``os.environ`` (without
    overriding already-set vars unless ``override``). Returns the parsed dict.

    Quietly does nothing if no .env is found — real environment vars still win.
    """
    start = Path(path) if path else Path.cwd()
    start = start if start.is_dir() else start.parent
    env_file = None
    for d in [start, *start.parents]:
        candidate = d / ".env"
        if candidate.is_file():
            env_file = candidate
            break
    parsed: dict[str, str] = {}
    if env_file is None:
        return parsed
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        key = key.strip()
        val = _parse_env_value(raw)
        if not val:
            continue
        parsed[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return parsed


@dataclass
class ProviderKeys:
    tavily: str | None = None          # web search
    firecrawl: str | None = None       # robust fetch/extract
    anthropic: str | None = None       # synthesis (Claude)
    openai: str | None = None          # optional alt synthesis
    openrouter: str | None = None      # optional alt synthesis
    perplexity: str | None = None      # optional grounded search
    github: str | None = None          # optional, raises GitHub API rate limits

    @classmethod
    def from_env(cls, env: dict | None = None) -> "ProviderKeys":
        e = env if env is not None else os.environ
        def g(*names: str) -> str | None:
            for n in names:
                v = e.get(n)
                if v:
                    return v.strip()
            return None
        return cls(
            tavily=g("TAVILY_API_KEY", "FRONTIER_TAVILY_KEY"),
            firecrawl=g("FIRECRAWL_API_KEY", "FRONTIER_FIRECRAWL_KEY"),
            anthropic=g("ANTHROPIC_API_KEY", "FRONTIER_ANTHROPIC_KEY"),
            openai=g("OPENAI_API_KEY"),
            openrouter=g("OPENROUTER_API_KEY"),
            perplexity=g("PERPLEXITY_API_KEY"),
            github=g("GITHUB_TOKEN", "GH_TOKEN"),
        )

    def available(self) -> list[str]:
        return [k for k, v in self.__dict__.items() if v]


@dataclass
class Settings:
    keys: ProviderKeys = field(default_factory=ProviderKeys.from_env)
    # Default synthesis model (Anthropic path). Overridable via env.
    anthropic_model: str = os.environ.get("FRONTIER_ANTHROPIC_MODEL", "claude-opus-4-8")
    http_timeout: float = float(os.environ.get("FRONTIER_HTTP_TIMEOUT", "30"))
    user_agent: str = os.environ.get(
        "FRONTIER_USER_AGENT",
        "frontier-recon/0.1 (+research reconnaissance; respects robots & rate limits)",
    )

    @classmethod
    def load(cls, env: dict | None = None, dotenv: bool = True) -> "Settings":
        if dotenv and env is None:
            load_dotenv()
        return cls(keys=ProviderKeys.from_env(env))


# Rough per-call cost estimates (USD) for budget accounting. Best-effort only;
# the authoritative caps are wall-time and fetch-count, which are exact.
COST_ESTIMATES = {
    "tavily_search": 0.005,
    "firecrawl_fetch": 0.002,
    "web_fetch": 0.0,
    "arxiv_api": 0.0,
    "github_api": 0.0,
    "pwc_api": 0.0,
    # LLM cost is computed from real token usage when available; this is a fallback.
    "anthropic_synthesis": 0.05,
}
