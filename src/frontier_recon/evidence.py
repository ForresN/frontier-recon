"""Evidence store — the audit substrate.

Every fetch in a run is persisted here as (a) a JSON record and (b) the raw bytes.
A citation is only valid if it resolves to a record in this store whose:
  * raw bytes re-hash to the recorded ``content_sha256`` (tamper / fabrication check),
  * ``fetched_at`` falls inside the run window, and
  * cited ``quote`` is a verbatim (normalized) substring of ``extracted_text``.

The store is the single side effect of a run, alongside the brief itself.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .schema import (
    EvidenceRecord,
    EvidenceScores,
    Snippet,
    SourceType,
    normalize,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonicalize_url(url: str) -> str:
    """Strip fragments and common tracking params; lower-case host. Used for dedup
    and for the stable source_id."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    host = parts.netloc.lower()
    # drop trailing slash on path (but keep root "/")
    path = parts.path.rstrip("/") or "/"
    query = "&".join(
        q for q in parts.query.split("&")
        if q and not q.split("=")[0].lower().startswith(("utm_", "ref", "fbclid", "gclid"))
    )
    return urlunsplit((parts.scheme.lower(), host, path, query, ""))


def make_source_id(canonical_url: str, content_sha: str) -> str:
    h = hashlib.sha256(f"{canonical_url}\n{content_sha}".encode("utf-8")).hexdigest()
    return "src_" + h[:12]


_SAFE = re.compile(r"[^a-zA-Z0-9_.-]")


def _safe_name(source_id: str, ext: str) -> str:
    return f"{_SAFE.sub('_', source_id)}{ext}"


class EvidenceStore:
    """Filesystem-backed, append-only within a run. No network here — adapters do
    the fetching and hand bytes to ``add``."""

    def __init__(self, root: str | Path, run_id: str):
        self.root = Path(root)
        self.run_id = run_id
        self.dir = self.root / "evidence"
        self.raw_dir = self.dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, EvidenceRecord] = {}
        self._by_canonical: dict[str, str] = {}  # canonical_url -> source_id

    # --- writing ----------------------------------------------------------- #
    def add(
        self,
        *,
        url: str,
        raw_bytes: bytes,
        extracted_text: str,
        source_type: SourceType,
        fetch_method: str,
        fetched_at: str,
        title: str = "",
        http_status: int | None = None,
        published_at: str | None = None,
        scores: EvidenceScores | None = None,
        ext: str = ".bin",
    ) -> EvidenceRecord:
        canonical = canonicalize_url(url)
        content_sha = sha256_bytes(raw_bytes)

        # Dedup: same canonical url + identical content -> reuse existing record.
        if canonical in self._by_canonical:
            existing = self._records[self._by_canonical[canonical]]
            if existing.content_sha256 == content_sha:
                return existing

        source_id = make_source_id(canonical, content_sha)
        raw_name = _safe_name(source_id, ext)
        raw_path = self.raw_dir / raw_name
        raw_path.write_bytes(raw_bytes)

        rec = EvidenceRecord(
            source_id=source_id,
            url=url,
            canonical_url=canonical,
            title=title,
            source_type=source_type,
            fetch_method=fetch_method,
            http_status=http_status,
            fetched_at=fetched_at,
            run_id=self.run_id,
            content_sha256=content_sha,
            raw_path=str(raw_path.relative_to(self.root)).replace("\\", "/"),
            extracted_text=extracted_text,
            published_at=published_at,
            scores=scores or EvidenceScores(),
        )
        self._records[source_id] = rec
        self._by_canonical[canonical] = source_id
        self._persist(rec)
        return rec

    def make_snippet(self, source_id: str, quote: str) -> Snippet | None:
        """Create a snippet IF the quote is a verbatim (normalized) substring of the
        source. Returns None otherwise (the caller then drops/flags the citation)."""
        rec = self._records.get(source_id)
        if rec is None:
            return None
        span = find_quote_span(rec.extracted_text, quote)
        if span is None:
            return None
        start, end = span
        exact = rec.extracted_text[start:end]
        snip = Snippet(
            snippet_id=f"sn_{source_id[4:]}_{start}",
            text=exact,
            char_span=(start, end),
            sha256=sha256_text(exact),
        )
        rec.snippets.append(snip)
        self._persist(rec)
        return snip

    def _persist(self, rec: EvidenceRecord) -> None:
        path = self.dir / _safe_name(rec.source_id, ".json")
        path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")

    # --- reading / verification ------------------------------------------- #
    def get(self, source_id: str) -> EvidenceRecord | None:
        return self._records.get(source_id)

    def all(self) -> list[EvidenceRecord]:
        return list(self._records.values())

    def verify_record_bytes(self, rec: EvidenceRecord) -> bool:
        """Re-hash the raw bytes on disk and compare to the recorded sha. The core
        tamper / fabrication check used by the guard."""
        p = self.root / rec.raw_path
        if not p.exists():
            return False
        return sha256_bytes(p.read_bytes()) == rec.content_sha256

    def merkle_root(self) -> str:
        leaves = sorted(r.content_sha256 for r in self._records.values())
        return sha256_text("".join(leaves)) if leaves else ""

    # --- loading an existing store (for CI / audit) ------------------------ #
    @classmethod
    def load(cls, root: str | Path) -> "EvidenceStore":
        root = Path(root)
        # run_id is informational when loading; pull it from the first record.
        store = cls.__new__(cls)
        store.root = root
        store.dir = root / "evidence"
        store.raw_dir = store.dir / "raw"
        store._records = {}
        store._by_canonical = {}
        store.run_id = ""
        if store.dir.exists():
            for jf in sorted(store.dir.glob("*.json")):
                rec = EvidenceRecord.model_validate_json(jf.read_text(encoding="utf-8"))
                store._records[rec.source_id] = rec
                store._by_canonical[rec.canonical_url] = rec.source_id
                store.run_id = store.run_id or rec.run_id
        return store


def find_quote_span(haystack: str, quote: str) -> tuple[int, int] | None:
    """Locate ``quote`` inside ``haystack`` using normalized matching, and map the
    match back to a character span in the ORIGINAL haystack.

    We normalise both sides (NFKC + casefold + whitespace-collapse) so quotes are
    robust to formatting, but the words must still appear in order. Returns the
    original-text span, or None if the (normalized) quote is not present.
    """
    if not quote or not quote.strip():
        return None
    norm_hay = normalize(haystack)
    norm_q = normalize(quote)
    if not norm_q:
        return None
    idx = norm_hay.find(norm_q)
    if idx == -1:
        return None
    # Map normalized index back to an approximate original span by walking the
    # original string and counting normalized characters. Whitespace collapses to
    # single spaces in the normalized form, so we track that.
    return _map_norm_span_to_original(haystack, idx, len(norm_q))


def _map_norm_span_to_original(original: str, norm_start: int, norm_len: int) -> tuple[int, int]:
    """Best-effort mapping of a span in normalize(original) back to original.

    normalize() = NFKC + casefold + collapse runs of whitespace to one space and
    strip leading/trailing. We re-walk the original applying the same collapse to
    find where the normalized index lands. This is approximate at unicode-fold
    boundaries but always returns a real substring of ``original`` that re-normalises
    to contain the quote — which is all the guard requires.
    """
    import unicodedata

    norm_pos = 0
    start_orig: int | None = None
    end_orig: int | None = None
    prev_was_space = True  # leading whitespace is stripped in normalize()
    i = 0
    n = len(original)
    target_end = norm_start + norm_len
    while i < n:
        ch = original[i]
        folded = unicodedata.normalize("NFKC", ch).casefold()
        is_space = ch.isspace() or (folded.isspace() if folded else False)
        if is_space:
            if not prev_was_space:
                # this contributes exactly one normalized space char
                if norm_pos == norm_start and start_orig is None:
                    start_orig = i
                norm_pos += 1
                if norm_pos >= target_end and end_orig is None:
                    end_orig = i
                    break
            prev_was_space = True
            i += 1
            continue
        prev_was_space = False
        flen = len(folded) if folded else 1
        for _ in range(max(1, flen)):
            if norm_pos == norm_start and start_orig is None:
                start_orig = i
            norm_pos += 1
            if norm_pos >= target_end and end_orig is None:
                end_orig = i + 1
                break
        if end_orig is not None:
            break
        i += 1
    if start_orig is None:
        start_orig = 0
    if end_orig is None:
        end_orig = n
    return (start_orig, end_orig)
